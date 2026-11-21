"""Stage 2 - IMAGE_PARSE: camera masks, object segmentation, optional anonymisation.

  masks/<camera>.png       static validity mask (scanner body, lens rim, vignette = 0),
                           derived from per-pixel temporal variation over the whole scan
  seg/<camera>/<t>.png     people / vehicles (YOLO-seg, GPU) -> never used for colour
  anon/<camera>/<t>.jpg    copies with people (and plates, if a plate model is given) blurred
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..calib import kb4_unproject
from ..util import log, write_json

NAME = "images"
SEG_SCALE = 4          # seg masks stored at 1/4 resolution


def auto_mask(files, w, h, n_sample=120, scale=8, erode_frac=0.012):
    """Pixels whose appearance changes across the scan belong to the scene."""
    import cv2
    pick = np.linspace(0, len(files) - 1, min(n_sample, len(files))).astype(int)
    sw, sh = w // scale, h // scale

    def load(i):
        im = cv2.imread(files[i], cv2.IMREAD_GRAYSCALE)
        return cv2.resize(im, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)

    with ThreadPoolExecutor(16) as ex:
        stack = np.stack(list(ex.map(load, pick)))
    std = stack.std(0)
    mean = stack.mean(0)
    thr = max(6.0, np.percentile(std, 60) * 0.35)
    m = ((std > thr) & (mean > 8)).astype(np.uint8)
    k = max(3, (sw // 100) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    # fill holes (static objects inside the view that never changed are still scene)
    ff = m.copy()
    cv2.floodFill(ff, np.zeros((sh + 2, sw + 2), np.uint8), (0, 0), 1)
    m = m | (1 - ff)
    k2 = max(3, (sw // 30) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2)))
    m = cv2.resize(m * 255, (w, h), interpolation=cv2.INTER_LINEAR)
    m = cv2.GaussianBlur(m, (0, 0), w / 400) > 127
    e = max(3, int(w * erode_frac) | 1)
    m = cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e)))
    return m.astype(bool)


def find_model(ctx, name):
    for p in (name, os.path.join(ctx.project_root, "models", name)):
        if p and os.path.exists(p):
            return p
    return None


def segment(ctx, cam, files, out_dir, cfg, anon_dir=None):
    import cv2
    import torch
    from ultralytics import YOLO
    model_path = find_model(ctx, cfg["seg_model"])
    if not model_path:
        raise FileNotFoundError(f"segmentation model {cfg['seg_model']} not found in models/ "
                                "(run setup/download_models.sh on a machine with internet)")
    model = YOLO(model_path)
    plate = YOLO(find_model(ctx, cfg["plate_model"])) if cfg.get("anonymize") and cfg.get("plate_model") \
        and find_model(ctx, cfg["plate_model"]) else None
    dev = 0 if torch.cuda.is_available() else "cpu"
    os.makedirs(out_dir, exist_ok=True)
    if anon_dir:
        os.makedirs(anon_dir, exist_ok=True)
    n_obj = 0
    io = ThreadPoolExecutor(12)
    B = 16
    # decode at half resolution (libjpeg DCT scaling, ~3x faster): YOLO runs at 1536 px and
    # masks are stored at 1/4 resolution anyway; full resolution only when blurring
    flag = cv2.IMREAD_COLOR if anon_dir else cv2.IMREAD_REDUCED_COLOR_2
    read = lambda fs: [io.submit(cv2.imread, f, flag) for f in fs]
    nxt = read(files[0:B])
    try:
        from ultralytics.utils import LOGGER
        LOGGER.setLevel(40)                    # silence per-call deprecation warnings
    except Exception:
        pass
    for s in range(0, len(files), B):
        batch = files[s:s + B]
        imgs = [f.result() for f in nxt]
        nxt = read(files[s + B:s + 2 * B])     # prefetch while the GPU works
        res = model.predict(imgs, imgsz=1536, conf=cfg["seg_conf"], classes=cfg["seg_classes"],
                            device=dev, verbose=False, retina_masks=False, half=dev == 0)
        for f, im, r in zip(batch, imgs, res):
            H, W = im.shape[:2]
            f_ = 1 if anon_dir else 2                                    # half-res decode
            ms = (H * f_ // SEG_SCALE, W * f_ // SEG_SCALE)
            m = np.zeros(ms, np.uint8)
            people = np.zeros_like(m)
            if r.masks is not None and len(r.masks):
                mk = r.masks.data > 0.5                                  # on the GPU
                cl = r.boxes.cls.to(torch.int64)
                allm = mk.any(0).to(torch.uint8).cpu().numpy() * 255
                m = cv2.resize(allm, (ms[1], ms[0]), interpolation=cv2.INTER_NEAREST)
                if anon_dir and (cl == 0).any():
                    pm = mk[cl == 0].any(0).to(torch.uint8).cpu().numpy() * 255
                    people = cv2.resize(pm, (ms[1], ms[0]), interpolation=cv2.INTER_NEAREST)
                n_obj += len(mk)
            m = cv2.dilate(m, np.ones((9, 9), np.uint8))
            name = os.path.basename(f)[:-4]
            io.submit(cv2.imwrite, os.path.join(out_dir, name + ".png"), m)
            if anon_dir:
                blur_reg = cv2.resize(cv2.dilate(people, np.ones((15, 15), np.uint8)), (W, H)) > 127
                if plate is not None:
                    for bx in plate.predict(im, conf=0.3, device=dev, verbose=False)[0].boxes.xyxy.cpu().numpy():
                        x0, y0, x1, y1 = bx.astype(int)
                        blur_reg[max(0, y0):y1, max(0, x0):x1] = True
                out = im.copy()
                if blur_reg.any():
                    k = cfg["blur_kernel"] | 1
                    small = cv2.resize(im, (W // 4, H // 4))
                    bl = cv2.resize(cv2.GaussianBlur(small, (k, k), 0), (W, H))
                    out[blur_reg] = bl[blur_reg]
                io.submit(cv2.imwrite, os.path.join(anon_dir, os.path.basename(f)), out,
                          [cv2.IMWRITE_JPEG_QUALITY, 95])
        if s % 400 == 0:
            log(f"  {cam}: {s}/{len(files)}")
    io.shutdown()
    return n_obj


def run(ctx):
    import cv2
    cfg = ctx.cfg["images"]
    d = ctx.stage_dir(NAME)
    scan = ctx.scan()
    imgs = scan.images()
    if not imgs:
        log("no camera images in this scan")
        return
    os.makedirs(os.path.join(d, "masks"), exist_ok=True)
    rep = {}
    for c in scan.cal.cameras:
        if c["name"] not in imgs:
            continue
        _, files = imgs[c["name"]]
        mp = os.path.join(d, "masks", c["name"] + ".png")
        fixed = os.path.join(cfg.get("mask_dir") or "", f"camera_{c['index']}.png")
        if cfg.get("mask_dir") and os.path.exists(fixed):
            m = cv2.imread(fixed, cv2.IMREAD_GRAYSCALE) > 127
        else:
            m = auto_mask(files, c["width"], c["height"]) if cfg["auto_mask"] \
                else np.ones((c["height"], c["width"]), bool)
            # calibrated field of view: the lens rim sits near 90 deg and mirrors the scene
            uu, vv = np.meshgrid(np.arange(c["width"], dtype=np.float64), np.arange(c["height"], dtype=np.float64))
            ray = kb4_unproject(c["K"], c["D"], uu, vv)
            m &= np.degrees(np.arccos(np.clip(ray[..., 2], -1, 1))) < cfg.get("max_theta_deg", 80.0)
        cv2.imwrite(mp, m.astype(np.uint8) * 255)
        rep[c["name"]] = {"images": len(files), "mask_valid_fraction": float(m.mean())}
        log(f"{c['name']}: mask keeps {m.mean() * 100:.1f}% of pixels")
        if cfg["segment"]:
            try:
                n = segment(ctx, c["name"], files, os.path.join(d, "seg", c["name"]), cfg,
                            os.path.join(d, "anon", c["name"]) if cfg.get("anonymize") else None)
                rep[c["name"]]["segmented_objects"] = n
                log(f"{c['name']}: {n} people/vehicle instances masked")
            except (ImportError, FileNotFoundError) as e:
                log(f"segmentation skipped: {e}")
    write_json(os.path.join(d, "report.json"), rep)

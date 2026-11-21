#!/usr/bin/env python3
"""Render the README media (GIFs and figures) from processed scans.

    python tools/make_media.py OUTDIR --hall RUN --loop RUN --loop-ref STUDIO_POSES.csv [--only name,...]

Everything is rendered from openlixel outputs with a small GPU point-splat renderer;
people in photos and panoramas are blurred with the YOLO segmentation model.
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openlixel.util import load_cloud, read_las  # noqa: E402

BG = (22, 27, 34)        # GitHub dark-ish background (RGB)


# ------------------------------------------------------------------ renderer ----
def look_at(eye, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    R = np.stack([r, -u, f])                      # camera: x right, y down, z forward
    return R, -R @ eye


def splat(xyz, rgb, R, t, W, H, fov_deg, torch, dev, ss=2, size=1):
    """Z-buffered point splatting, rendered at ss x resolution then area-downsampled."""
    Ws, Hs = W * ss, H * ss
    f = (Ws / 2) / np.tan(np.radians(fov_deg) / 2)
    Rt = torch.as_tensor(R, dtype=torch.float32, device=dev)
    tt = torch.as_tensor(t, dtype=torch.float32, device=dev)
    pc = xyz @ Rt.T + tt
    z = pc[:, 2]
    ok = z > 0.2
    pc, z, col = pc[ok], z[ok], rgb[ok]
    u = (pc[:, 0] / z * f + Ws / 2).long()
    v = (pc[:, 1] / z * f + Hs / 2).long()
    zb = torch.full((Ws * Hs,), float("inf"), device=dev)
    img = torch.zeros((Ws * Hs, 3), device=dev)
    for du in range(size + 1):
        for dv in range(size + 1):
            uu, vv = u + du, v + dv
            m = (uu >= 0) & (uu < Ws) & (vv >= 0) & (vv < Hs)
            lin = vv[m] * Ws + uu[m]
            zb.scatter_reduce_(0, lin, z[m], reduce="amin")
    for du in range(size + 1):
        for dv in range(size + 1):
            uu, vv = u + du, v + dv
            m = (uu >= 0) & (uu < Ws) & (vv >= 0) & (vv < Hs)
            lin = vv[m] * Ws + uu[m]
            front = z[m] <= zb[lin] * 1.002
            img[lin[front]] = col[m][front]
    empty = ~torch.isfinite(zb)
    img[empty] = torch.tensor(BG, dtype=torch.float32, device=dev)
    out = img.view(Hs, Ws, 3).clamp(0, 255).byte().cpu().numpy()
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_AREA)


def save_gif(frames, path, fps=15, colors=192):
    from PIL import Image
    ims = [Image.fromarray(f).quantize(colors=colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
           for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0, optimize=True)
    print(f"  {path}: {len(frames)} frames, {os.path.getsize(path) / 1e6:.1f} MB")


def label(img, text, xy=(16, 34), scale=0.8):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return img


# ------------------------------------------------------------ anonymiser ----
_YOLO = None


def blur_people(img_rgb, root):
    """Blur every detected person (YOLO11x-seg), like the pipeline's anonymise option."""
    global _YOLO
    from ultralytics import YOLO
    if _YOLO is None:
        _YOLO = YOLO(os.path.join(root, "models", "yolo11x-seg.pt"))
    H, W = img_rgb.shape[:2]
    r = _YOLO.predict(img_rgb[:, :, ::-1], imgsz=1536, conf=0.15, classes=[0], verbose=False)[0]
    if r.masks is None or not len(r.masks):
        return img_rgb
    m = (r.masks.data.any(0).cpu().numpy() * 255).astype(np.uint8)
    m = cv2.resize(m, (W, H)) > 127
    m = cv2.dilate(m.astype(np.uint8), np.ones((max(3, W // 60),) * 2, np.uint8)).astype(bool)
    small = cv2.resize(img_rgb, (W // 16, H // 16), interpolation=cv2.INTER_AREA)
    bl = cv2.resize(cv2.GaussianBlur(small, (5, 5), 0), (W, H), interpolation=cv2.INTER_LINEAR)
    out = img_rgb.copy()
    out[m] = bl[m]
    return out


# ----------------------------------------------------------------- media ----
def latest(run, stage):
    c = sorted(d for d in os.listdir(run) if d.endswith("_" + stage) and os.path.isdir(os.path.join(run, d, "cloud")))
    return os.path.join(run, c[-1], "cloud")


def dollhouse(d, cut=2.3):
    """Drop the roof: keep points below ground + cut."""
    xyz = d["xyz"]
    cls = d.get("cls")
    zg = np.median(xyz[cls == 2, 2]) if cls is not None and (cls == 2).sum() > 1000 else np.percentile(xyz[:, 2], 2)
    lo, hi = np.percentile(xyz[:, :2], 1, axis=0), np.percentile(xyz[:, :2], 99, axis=0)
    m = (xyz[:, 2] < zg + cut) & np.all((xyz[:, :2] >= lo - 2) & (xyz[:, :2] <= hi + 2), axis=1)
    return m, zg


def hero(a, out, torch, dev, n=60, W=640, H=360):
    d = read_las(os.path.join(a.hall, "output", "map_1cm.las"))
    m, zg = dollhouse(d)
    xyz = torch.as_tensor(d["xyz"][m], dtype=torch.float32, device=dev)
    rgb = torch.as_tensor(d["rgb"][m], dtype=torch.float32, device=dev)
    lo, hi = d["xyz"][m].min(0), d["xyz"][m].max(0)
    c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, zg])
    rad = 0.78 * np.linalg.norm(hi[:2] - lo[:2])
    frames = []
    for k in range(n if not a.test else 1):
        ang = 2 * np.pi * k / n + np.radians(30)
        eye = c + np.array([rad * np.cos(ang), rad * np.sin(ang), 0.55 * rad])
        R, t = look_at(eye, c + np.array([0, 0, 1.0]))
        frames.append(splat(xyz, rgb, R, t, W, H, 50, torch, dev, size=1))
    if a.test:
        cv2.imwrite(os.path.join(out, "_test_hero.jpg"), frames[0][:, :, ::-1])
        return
    save_gif(frames, os.path.join(out, "hero_orbit.gif"), fps=12, colors=128)
    cv2.imwrite(os.path.join(out, "hero_still.jpg"), frames[n // 8][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])


def dynamic(a, out, torch, dev, W=900, H=500):
    run = a.hall
    dd = [x for x in os.listdir(run) if x.endswith("_dynamic")][0]
    keep = load_cloud(os.path.join(run, dd, "cloud"), fields={"xyz", "intensity"})
    rem = load_cloud(os.path.join(run, dd, "removed"), fields={"xyz"})
    s = slice(None, None, 3)
    xyz = np.concatenate([keep["xyz"][s], rem["xyz"]])
    g = np.clip(keep["intensity"][s].astype(float) * 1.6 + 40, 0, 200)
    rgb = np.concatenate([np.c_[g, g, g], np.tile([[255, 60, 60]], (len(rem["xyz"]), 1))])
    zg = np.percentile(keep["xyz"][s][:, 2], 3)
    m = xyz[:, 2] < zg + 2.3
    lo, hi = np.percentile(xyz[m, :2], 1, axis=0), np.percentile(xyz[m, :2], 99, axis=0)
    m &= np.all((xyz[:, :2] >= lo) & (xyz[:, :2] <= hi), axis=1)
    X = torch.as_tensor(xyz[m], dtype=torch.float32, device=dev)
    C = torch.as_tensor(rgb[m], dtype=torch.float32, device=dev)
    c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, zg])
    rad = 0.55 * np.linalg.norm(hi - lo)
    eye = c + np.array([rad * 0.6, -rad * 0.8, 0.9 * rad])
    R, t = look_at(eye, c)
    img = splat(X, C, R, t, W, H, 50, torch, dev, size=1)
    label(img, f"red: {len(rem['xyz']):,} points on moving things (the operator, passers-by) - removed")
    cv2.imwrite(os.path.join(out, "dynamic_removal.jpg"), img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("  dynamic_removal.jpg")


def denoise_gif(a, out, torch, dev):
    run = a.loop
    raw = np.load(os.path.join(latest(run, "filter"), "xyz.npy"))
    den = np.load(os.path.join(latest(run, "denoise"), "xyz.npy"))
    cls = np.load(os.path.join(latest(run, "filter"), "cls.npy"))
    zg = np.median(raw[cls == 2, 2]) if (cls == 2).sum() > 1000 else np.percentile(raw[:, 2], 2)
    band = (raw[:, 2] > zg + 1.0) & (raw[:, 2] < zg + 1.08)
    xy = raw[band, :2]
    # pick the 4x4 m window with the most structure (occupied 2 cm cells), so corners show
    cells = np.unique(np.floor(xy / 0.02).astype(np.int64), axis=0) * 0.02
    H2, xe, ye = np.histogram2d(cells[:, 0], cells[:, 1], bins=[np.arange(xy[:, 0].min(), xy[:, 0].max() + 4, 2),
                                                                np.arange(xy[:, 1].min(), xy[:, 1].max() + 4, 2)])
    H4 = H2[:-1, :-1] + H2[1:, :-1] + H2[:-1, 1:] + H2[1:, 1:]          # 4x4 m windows, 2 m stride
    i, j = np.unravel_index(np.argmax(H4), H4.shape)
    x0, y0, S, px = xe[i], ye[j], 4.0, 0.004
    n = int(S / px)
    tiles = []
    for name, P in (("raw lidar", raw), ("openlixel denoise", den)):
        pb = P[band]
        mm = (pb[:, 0] >= x0) & (pb[:, 0] < x0 + S) & (pb[:, 1] >= y0) & (pb[:, 1] < y0 + S)
        u = ((pb[mm, 0] - x0) / px).astype(int).clip(0, n - 1)
        v = ((pb[mm, 1] - y0) / px).astype(int).clip(0, n - 1)
        acc = np.zeros((n, n))
        np.add.at(acc, (n - 1 - v, u), 1)
        g = (np.clip(acc / 3, 0, 1) * 255).astype(np.uint8)
        img = np.full((n, n, 3), BG, np.uint8)
        img[g > 0] = np.stack([g, (g * 0.85).astype(np.uint8), (g * 0.35).astype(np.uint8)], -1)[g > 0]
        img = cv2.resize(img, (600, 600), interpolation=cv2.INTER_AREA)
        tiles.append(label(img, name))
    frames = [tiles[0]] * 14 + [tiles[1]] * 14
    save_gif(frames, os.path.join(out, "denoise_toggle.gif"), fps=10, colors=64)
    side = np.concatenate([tiles[0], np.full((600, 8, 3), 255, np.uint8), tiles[1]], 1)
    cv2.imwrite(os.path.join(out, "denoise_side.jpg"), side[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])


def colour(a, out, torch, dev):
    files = sorted(glob.glob(os.path.join(a.colour_dir, "view*.jpg")))
    best = None
    for f in files:
        im = cv2.imread(f)[:, :, ::-1]
        w = im.shape[1] // 3
        cov = (im[:, w:2 * w].sum(2) > 0).mean()
        if best is None or cov > best[0]:
            best = (cov, im)
    im = best[1].copy()
    w = im.shape[1] // 3
    im[:, :w] = blur_people(np.ascontiguousarray(im[:, :w]), a.root)
    for k, t in enumerate(["photo (held out)", "openlixel", "K1 on-board map"]):
        label(im[:, k * w:(k + 1) * w], t, scale=0.7)
    cv2.imwrite(os.path.join(out, "colour_compare.jpg"), cv2.resize(im, (1500, 375), interpolation=cv2.INTER_AREA)[:, :, ::-1],
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("  colour_compare.jpg")


def pano(a, out, torch, dev, W=600, H=300):
    ps = sorted(glob.glob(os.path.join(a.loop, "output", "panoramas", "*.jpg")))
    p = cv2.imread(ps[len(ps) // 3])[:, :, ::-1]
    p = blur_people(np.ascontiguousarray(p), a.root)
    cv2.imwrite(os.path.join(out, "panorama.jpg"), cv2.resize(p, (2048, 1024), interpolation=cv2.INTER_AREA)[:, :, ::-1],
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    small = cv2.resize(p, (1440, 720), interpolation=cv2.INTER_AREA)
    wide = np.concatenate([small, small], 1)
    frames = []
    for k in range(48):
        x = int(1440 * k / 48)
        crop = wide[120:600, x:x + 960]
        frames.append(cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA))
    save_gif(frames, os.path.join(out, "panorama_pan.gif"), fps=10, colors=128)


def floorplan(a, out, torch, dev):
    for run, name in ((a.hall, "floorplan_hall.jpg"),):
        im = cv2.imread(os.path.join(run, "output", "preview_top.jpg"))
        s = 1200 / max(im.shape[:2])
        cv2.imwrite(os.path.join(out, name), cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(" ", name)


def trajectory(a, out, torch, dev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from compare_traj import load
    from openlixel.stages.slam import umeyama
    ref = load(a.loop_ref)
    ours = load(os.path.join(a.loop, "03_slam", "trajectory.tum"))
    onb = load(os.path.join(a.loop, "01_ingest", "project_data", "poses.csv"))
    t = ref.t[(ref.t >= ours.t[0]) & (ref.t <= ours.t[-1])]
    out_d = {}
    for name, tr in (("openlixel (GLIM)", ours), ("K1 on-board", onb)):
        p = tr.at(t)[1]
        R, tt = umeyama(p, ref.at(t)[1])
        p = p @ R.T + tt
        out_d[name] = (p, np.linalg.norm(p - ref.at(t)[1], axis=1))
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#888", "axes.labelcolor": "#ccc",
                         "xtick.color": "#ccc", "ytick.color": "#ccc", "text.color": "#ddd"})
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), facecolor="#161b22", gridspec_kw={"width_ratios": [1.1, 1]})
    for x in ax:
        x.set_facecolor("#161b22")
    rp = ref.at(t)[1]
    ax[0].plot(rp[:, 0], rp[:, 1], color="#ffffff", lw=4, alpha=0.35, label="Lixel Studio (optimised)")
    ax[0].plot(*out_d["openlixel (GLIM)"][0][:, :2].T, color="#3fb950", lw=1.4, label="openlixel (GLIM)")
    ax[0].plot(*out_d["K1 on-board"][0][:, :2].T, color="#d29922", lw=1.0, ls="--", label="K1 on-board")
    ax[0].plot(*rp[0, :2], "o", color="#58a6ff", ms=8)
    ax[0].set_aspect("equal"); ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]")
    ax[0].set_title("113 m closed loop (scan 2025-11-04-160511)", color="#ddd")
    ax[0].legend(facecolor="#0d1117", edgecolor="#444", loc="best")
    for name, col in (("openlixel (GLIM)", "#3fb950"), ("K1 on-board", "#d29922")):
        e = out_d[name][1] * 1000
        ax[1].plot(t - t[0], e, color=col, lw=1, label=f"{name}: RMSE {np.sqrt((e ** 2).mean()):.1f} mm")
    ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("position difference to Lixel Studio [mm]")
    ax[1].set_title("Deviation from Lixel Studio's trajectory", color="#ddd")
    ax[1].legend(facecolor="#0d1117", edgecolor="#444"); ax[1].grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "trajectory_vs_studio.png"), dpi=110, facecolor=fig.get_facecolor())
    print("  trajectory_vs_studio.png")


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--hall", required=True, help="run dir of a large scan (hero, dynamic, floor plan)")
    ap.add_argument("--loop", required=True, help="run dir with Lixel Studio reference (trajectory, denoise, pano)")
    ap.add_argument("--loop-ref", required=True, help="Lixel Studio Optimize/poses.csv for --loop")
    ap.add_argument("--colour-dir", default="", help="render_compare.py --out folder")
    ap.add_argument("--only", default="")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    a.root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jobs = {"hero": hero, "dynamic": dynamic, "denoise": denoise_gif, "colour": colour, "pano": pano,
            "floorplan": floorplan, "trajectory": trajectory}
    for name in (a.only.split(",") if a.only else jobs):
        if name == "colour" and not a.colour_dir:
            continue
        print(name)
        jobs[name](a, a.out, torch, dev)


if __name__ == "__main__":
    main()

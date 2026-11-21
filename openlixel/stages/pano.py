"""Extra - PANOSTITCH: gravity-levelled 360 equirectangular panoramas from the two
back-to-back fisheyes (GPU). Each output ray is mapped into both cameras with the
calibrated kb4 model; colours are feather-blended by angle from each optical axis."""
import os

import numpy as np

from ..calib import kb4_project
from ..util import log, write_json

NAME = "pano"


def fill_holes(img, valid, k=9, max_iter=40):
    """Fill invalid pixels on the GPU by repeated normalised box filtering from valid ones."""
    import torch.nn.functional as Fn
    v = valid.float()[None, None]
    x = (img.permute(2, 0, 1)[None] * v)
    for _ in range(max_iter):
        if bool(v.min() > 0):
            break
        num = Fn.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)
        den = Fn.avg_pool2d(v, k, 1, k // 2, count_include_pad=False)
        newv = (den > 0).float()
        fill = num / den.clamp_min(1e-6)
        x = x * v + fill * (1 - v) * newv
        v = torch_max(v, newv)
    return x[0].permute(1, 2, 0)


def torch_max(a, b):
    import torch
    return torch.maximum(a, b)


def run(ctx):
    import cv2
    import torch
    import torch.nn.functional as Fn
    from .colorize import _decode, image_source
    from .mapbuild import trajectory_for
    cfg = ctx.cfg["pano"]
    dev = ctx.device
    scan = ctx.scan()
    traj = trajectory_for(ctx)
    cams = scan.cal.cameras
    imgs = scan.images()
    if len(cams) < 2 or any(c["name"] not in imgs for c in cams):
        log("panoramas need both cameras")
        return
    from .export import output_dir
    out_dir = os.path.join(output_dir(ctx), "panoramas")
    os.makedirs(out_dir, exist_ok=True)
    W = cfg["width"]
    H = W // 2
    lon = (torch.arange(W, device=dev, dtype=torch.float64) + 0.5) / W * 2 * np.pi - np.pi
    lat = np.pi / 2 - (torch.arange(H, device=dev, dtype=torch.float64) + 0.5) / H * np.pi
    LA, LO = torch.meshgrid(lat, lon, indexing="ij")
    # pano frame: z up, x forward (heading of the scanner), y left
    d_pano = torch.stack([torch.cos(LA) * torch.cos(LO), -torch.cos(LA) * torch.sin(LO), torch.sin(LA)], -1).view(-1, 3)
    t0, f0 = imgs[cams[0]["name"]]
    t1, f1 = imgs[cams[1]["name"]]
    rows = []
    from concurrent.futures import ThreadPoolExecutor
    writer = ThreadPoolExecutor(8)
    for i in range(0, len(t0), cfg["every"]):
        j = int(np.argmin(np.abs(t1 - t0[i])))
        if abs(t1[j] - t0[i]) > 0.05 or t0[i] < traj.t[0] or t0[i] > traj.t[-1]:
            continue
        T_wb = traj.T_at(t0[i])
        R_wb = T_wb[:3, :3]
        fwd = R_wb[:, 0]
        yaw = np.arctan2(fwd[1], fwd[0])
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        acc = torch.zeros((H * W, 3), device=dev, dtype=torch.float32)
        wsum = torch.zeros(H * W, device=dev, dtype=torch.float32)
        for c, f in ((cams[0], f0[i]), (cams[1], f1[j])):
            R_cb = np.linalg.inv(c["T_imu_cam"])[:3, :3]
            R = torch.as_tensor(R_cb @ R_wb.T @ Rz, device=dev)
            dc = d_pano @ R.T
            u, v, th = kb4_project(c["K"].tolist(), c["D"].tolist(), dc)
            img = _decode(image_source(ctx, c["name"], f), dev).float().unsqueeze(0)
            g = torch.stack([u / (c["width"] - 1) * 2 - 1, v / (c["height"] - 1) * 2 - 1], -1).float().view(1, H, W, 2)
            col = Fn.grid_sample(img, g, mode="bilinear", align_corners=True).view(3, -1).T
            # panoramas use each lens up to just inside its rim (wider than the colour mask)
            lim = np.radians(cfg.get("max_theta_deg", 88.0))
            inside = (u >= 0) & (u <= c["width"] - 1) & (v >= 0) & (v <= c["height"] - 1) & (th < lim)
            wt = inside.float() * (lim - th).clamp(0, np.radians(cfg.get("feather_deg", 6.0))).float()
            acc += col * wt.unsqueeze(1)
            wsum += wt
        img_t = (acc / wsum.clamp_min(1e-6).unsqueeze(1)).view(H, W, 3)
        if cfg.get("fill_seams", True):
            img_t = fill_holes(img_t, wsum.view(H, W) > 0)            # ~2 deg band seen by neither lens
        pano = img_t.clamp(0, 255).byte().cpu().numpy()
        fn = os.path.join(out_dir, f"{t0[i]:.6f}.jpg")
        writer.submit(cv2.imwrite, fn, np.ascontiguousarray(pano[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        p = T_wb[:3, 3]
        rows.append((t0[i], *p, yaw))
    writer.shutdown()
    np.savetxt(os.path.join(out_dir, "poses.csv"), np.array(rows), delimiter=",", fmt="%.6f",
               header="t,x,y,z,yaw (pano frame: z up, x = scanner heading)")
    log(f"{len(rows)} panoramas -> {out_dir}")
    write_json(os.path.join(ctx.stage_dir(NAME), "report.json"), {"panoramas": len(rows), "dir": out_dir})

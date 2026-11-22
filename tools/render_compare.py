#!/usr/bin/env python3
"""Colour quality: render coloured point clouds from a real camera's pose and compare with
the photo it actually took. Use photos that were held out of colouring
(colorize.holdout_every) so no method is scored on images it copied from.

    python tools/render_compare.py WORKDIR [--ref REF.las] [--n 24] [--out DIR]

Reports mean absolute colour error (0-255) over pixels covered by every rendering, after a
global per-image gain fit (so exposure differences between images don't dominate).
--ref also renders another coloured map (e.g. the K1's on-board map.las), aligned to ours
through the trajectories, for a side-by-side score.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openlixel.calib import kb4_project  # noqa: E402
from openlixel.stages.ingest import Scan  # noqa: E402
from openlixel.stages.slam import umeyama  # noqa: E402
from openlixel.util import Trajectory, load_cloud, read_las  # noqa: E402

SCALE = 4          # render at 1/4 of the 4000x3000 fisheye resolution


def render(xyz_t, rgb_t, T_cw, cam, torch, max_dist=25.0):
    W, H = cam["width"] // SCALE, cam["height"] // SCALE
    K = [v / SCALE for v in cam["K"]]
    Tcw = torch.as_tensor(T_cw, dtype=xyz_t.dtype, device=xyz_t.device)
    pc = xyz_t @ Tcw[:3, :3].T + Tcw[:3, 3]
    d = pc.norm(dim=1)
    u, v, th = kb4_project(K, cam["D"].tolist(), pc)
    ok = (th < np.radians(85)) & (d > 0.3) & (d < max_dist) & (u >= 0) & (u < W - 0.5) & (v >= 0) & (v < H - 0.5)
    u, v, d, col = u[ok].round().long(), v[ok].round().long(), d[ok], rgb_t[ok]
    lin = v * W + u
    zb = torch.full((W * H,), float("inf"), device=xyz_t.device, dtype=d.dtype)
    zb.scatter_reduce_(0, lin, d, reduce="amin")
    front = d <= zb[lin] * 1.005
    img = torch.zeros((W * H, 3), device=xyz_t.device)
    img[lin[front]] = col[front].float()
    cov = torch.isfinite(zb)
    return img.view(H, W, 3), cov.view(H, W)


def main():
    import cv2
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--stage", default="colorize")
    ap.add_argument("--ref", default="")
    ap.add_argument("--ref-poses", default="", help="trajectory in the --ref map's frame (default: K1 on-board poses)")
    ap.add_argument("--ref-name", default="reference")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--out", default="")
    ap.add_argument("--radial", action="store_true",
                    help="fit the photo's gain as a + b*theta^2 (removes lens vignetting from the score, for every map)")
    ap.add_argument("--traj", default="", help="camera trajectory (default WORK/03_slam/trajectory.tum)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sd = [d for d in sorted(os.listdir(a.work)) if d.endswith("_" + a.stage)][0]
    cloud = load_cloud(os.path.join(a.work, sd, "cloud"), fields={"xyz", "rgb", "colored"})
    keep = cloud["colored"].astype(bool) if "colored" in cloud else np.ones(len(cloud["xyz"]), bool)
    maps = {"openlixel": (torch.as_tensor(cloud["xyz"][keep], device=dev), torch.as_tensor(cloud["rgb"][keep], device=dev))}
    traj = Trajectory.load_tum(a.traj or os.path.join(a.work, "03_slam", "trajectory.tum"))
    if a.ref:
        r = read_las(a.ref)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from compare_traj import load
        on = load(a.ref_poses) if a.ref_poses else \
            Trajectory.load_csv(os.path.join(a.work, "01_ingest", "project_data", "poses.csv"))
        t = on.t[(on.t >= traj.t[0]) & (on.t <= traj.t[-1])]
        R, tt = umeyama(on.at(t)[1], traj.at(t)[1])              # reference frame -> ours
        maps[a.ref_name] = (torch.as_tensor(r["xyz"] @ R.T + tt, device=dev),
                             torch.as_tensor(r["rgb"], device=dev))
    scan = Scan(os.path.join(a.work, "01_ingest"))
    cams = {c["name"]: c for c in scan.cal.cameras}
    hp = os.path.join(a.work, sd, "holdout.txt")
    if os.path.exists(hp):
        views = [l.split() for l in open(hp)]
        print(f"scoring {min(a.n, len(views))} held-out photos")
    else:
        imgs = scan.images()
        views = [(c, f"{t:.6f}", f) for c, (ts, fs) in imgs.items() for t, f in zip(ts, fs)][::7]
        print("WARNING: no held-out photos; scoring photos that were used for colouring")
    views = [v for v in views if traj.t[0] <= float(v[1]) <= traj.t[-1]]
    views = [views[i] for i in np.linspace(0, len(views) - 1, min(a.n, len(views))).astype(int)]
    mdir = [d for d in os.listdir(a.work) if d.endswith("_images")]
    errs = {k: [] for k in maps}
    from openlixel.calib import kb4_unproject
    thmap = {}
    for vi, (cname, t, f) in enumerate(views):
        cam = cams[cname]
        T_cw = np.linalg.inv(traj.T_at(float(t)) @ cam["T_imu_cam"])
        photo = cv2.imread(f)[:, :, ::-1]
        photo = cv2.resize(photo, (cam["width"] // SCALE, cam["height"] // SCALE), interpolation=cv2.INTER_AREA)
        P = torch.as_tensor(photo.copy(), device=dev).float()
        valid = torch.ones(P.shape[:2], dtype=torch.bool, device=dev)
        if mdir:
            mp = os.path.join(a.work, mdir[0], "masks", cname + ".png")
            if os.path.exists(mp):
                m = cv2.resize(cv2.imread(mp, 0), (P.shape[1], P.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
                valid &= torch.as_tensor(m, device=dev)
            sp = os.path.join(a.work, mdir[0], "seg", cname, os.path.basename(f)[:-4] + ".png")
            if os.path.exists(sp):
                s = cv2.resize(cv2.imread(sp, 0), (P.shape[1], P.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
                valid &= ~torch.as_tensor(s, device=dev)
        rend = {k: render(x, c, T_cw, cam, torch) for k, (x, c) in maps.items()}
        for _, cov in rend.values():
            valid &= cov
        if valid.sum() < 1000:
            continue
        tiles = [photo]
        for k, (img, _) in rend.items():
            pv, iv = P[valid], img[valid]
            if a.radial:
                if cname not in thmap:
                    Hs, Ws = P.shape[:2]
                    uu, vv = np.meshgrid((np.arange(Ws) + 0.5) * SCALE - 0.5, (np.arange(Hs) + 0.5) * SCALE - 0.5)
                    rays = kb4_unproject(cam["K"].tolist(), cam["D"].tolist(), uu.ravel(), vv.ravel())
                    thmap[cname] = torch.as_tensor(np.arccos(np.clip(rays[:, 2], -1, 1)).reshape(Hs, Ws), device=dev).float()
                t2 = (thmap[cname][valid] ** 2).unsqueeze(1).expand_as(iv)
                A = torch.stack([iv.reshape(-1), (iv * t2).reshape(-1)], 1)
                sol = torch.linalg.lstsq(A, pv.reshape(-1, 1)).solution
                errs[k].append(float((pv.reshape(-1) - (A @ sol).squeeze(1)).abs().mean()))
            else:
                g = (pv * iv).sum() / (iv * iv).sum().clamp_min(1)     # global gain (exposure)
                errs[k].append(float((pv - iv * g).abs().mean()))
            tiles.append(img.clamp(0, 255).byte().cpu().numpy())
        if a.out and vi < 6:
            os.makedirs(a.out, exist_ok=True)
            cv2.imwrite(os.path.join(a.out, f"view{vi}_{cname}.jpg"), np.concatenate(tiles, 1)[:, :, ::-1])
    print(f"{'map':12s} {'views':>5s} {'mean |error|':>13s} {'median':>8s}   (0-255, lower is better)")
    for k, e in errs.items():
        if e:
            print(f"{k:12s} {len(e):5d} {np.mean(e):13.2f} {np.median(e):8.2f}")
    if a.out:
        print("side-by-side images (photo | " + " | ".join(maps) + ") in", a.out)


if __name__ == "__main__":
    main()

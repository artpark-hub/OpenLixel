"""Stage 11 - COLOR: per-point RGB from the fisheye cameras, on the GPU.

For every image: points measured within +-window s of the exposure are moved into the
camera (trajectory @ image time, or SfM-refined camera pose), projected with the kb4
model, masked (scanner body / vignette mask, people/vehicles from segmentation), tested
for occlusion with a coarse depth buffer, and scored (angle from optical axis, time gap,
distance). Each point keeps its best observation. Exposure differences between images are
removed with per-image gains solved in the log domain (pass 1) before colouring (pass 2).
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..calib import kb4_project
from ..util import Trajectory, load_cloud, log, save_cloud, write_json

NAME = "colorize"


def _decode(path, device):
    import torch
    import torchvision.io as tio
    data = tio.read_file(path)
    if device.type == "cuda":
        try:
            return tio.decode_jpeg(data, device=device)              # nvJPEG
        except Exception:
            pass
    return tio.decode_jpeg(data).to(device)


def load_masks(ctx, cams):
    import cv2
    out = {}
    idir = os.path.join(ctx.stage_dir("images", create=False), "masks")
    for c in cams:
        p = os.path.join(idir, f"{c['name']}.png")
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE) if os.path.exists(p) else None
        out[c["name"]] = (m > 127) if m is not None else np.ones((c["height"], c["width"]), bool)
    return out


def seg_mask_path(ctx, cam, img_path):
    p = os.path.join(ctx.stage_dir("images", create=False), "seg", cam, os.path.basename(img_path)[:-4] + ".png")
    return p if os.path.exists(p) else None


def image_source(ctx, cam, img_path):
    if ctx.cfg["images"].get("anonymize"):
        p = os.path.join(ctx.stage_dir("images", create=False), "anon", cam, os.path.basename(img_path))
        if os.path.exists(p):
            return p
    return img_path


class Projector:
    def __init__(self, ctx, cloud, traj, cfg):
        import torch
        self.torch = torch
        self.dev = ctx.device
        self.cfg = cfg
        self.ctx = ctx
        order = np.argsort(cloud["time"], kind="stable")
        self.order = order
        self.T = cloud["time"][order]
        self.X = torch.as_tensor(cloud["xyz"][order], device=self.dev)
        self.traj = traj
        scan = ctx.scan()
        self.cams = {c["name"]: c for c in scan.cal.cameras}
        self.masks = {k: torch.as_tensor(v, device=self.dev) for k, v in load_masks(ctx, scan.cal.cameras).items()}
        self.refined = {}
        p = os.path.join(ctx.stage_dir("sfm", create=False), "camera_poses.npz")
        if ctx.has("sfm") and os.path.exists(p):
            z = np.load(p, allow_pickle=True)
            self.refined = dict(zip(z["keys"], z["T_world_cam"]))
            log(f"using {len(self.refined)} SfM-refined camera poses")

    def T_cam_world(self, cam, t, path):
        key = f"{cam}/{os.path.basename(path)}"
        if key in self.refined:
            return np.linalg.inv(self.refined[key])
        T_wb = self.traj.T_at(t)
        return np.linalg.inv(T_wb @ self.cams[cam]["T_imu_cam"])

    def observe(self, cam, t, path, img=None):
        """-> (point index [sorted order], score, u, v) of points visible in this image."""
        torch = self.torch
        c = self.cams[cam]
        cfg = self.cfg
        lo, hi = np.searchsorted(self.T, [t - cfg["window"], t + cfg["window"]])
        if hi <= lo:
            return None
        Tcw = torch.as_tensor(self.T_cam_world(cam, t, path), device=self.dev)
        pc = self.X[lo:hi] @ Tcw[:3, :3].T + Tcw[:3, 3]
        dist = pc.norm(dim=1)
        u, v, th = kb4_project(c["K"].tolist(), c["D"].tolist(), pc)
        W, H = c["width"], c["height"]
        ok = (th < np.radians(cfg["max_theta_deg"])) & (dist > 0.3) & (dist < cfg["max_dist"]) \
            & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
        idx = torch.nonzero(ok).squeeze(1)
        ui = u[idx].round().long().clamp(0, W - 1)
        vi = v[idx].round().long().clamp(0, H - 1)
        m = self.masks[cam][vi, ui]
        sp = seg_mask_path(self.ctx, cam, path)
        if sp is not None:
            import cv2
            seg = torch.as_tensor(cv2.imread(sp, cv2.IMREAD_GRAYSCALE) > 127, device=self.dev)
            m &= ~seg[(vi * seg.shape[0]) // H, (ui * seg.shape[1]) // W]
        idx, ui, vi = idx[m], ui[m], vi[m]
        if len(idx) == 0:
            return None
        d = dist[idx]
        s = cfg["depth_buffer_scale"]
        bw, bh = (W + s - 1) // s, (H + s - 1) // s
        lin = (vi // s) * bw + (ui // s)
        zb = torch.full((bw * bh,), float("inf"), device=self.dev, dtype=d.dtype)
        zb.scatter_reduce_(0, lin, d, reduce="amin")
        vis = d <= zb[lin] * (1 + cfg["occlusion_tol"]) + 0.05
        idx, ui, vi, d = idx[vis], ui[vis], vi[vis], d[vis]
        tt = torch.as_tensor(self.T[lo:hi], device=self.dev)[idx]
        score = th[idx] / np.radians(cfg["max_theta_deg"]) + 0.3 * (tt - t).abs() + 0.02 * d
        return idx + lo, score.float(), ui, vi


def solve_gains(obs_img, obs_pt, obs_lum, n_img, iters=30):
    """log(L_obs) = log(g_img) + log(A_pt); alternating least squares, mean log g = 0."""
    lg = np.zeros(n_img)
    y = np.log(np.clip(obs_lum, 2, 255))
    up, inv_p = np.unique(obs_pt, return_inverse=True)
    for _ in range(iters):
        la = np.bincount(inv_p, y - lg[obs_img]) / np.maximum(np.bincount(inv_p), 1)
        r = y - la[inv_p]
        cnt = np.bincount(obs_img, minlength=n_img)
        lg = np.where(cnt > 50, np.bincount(obs_img, r, minlength=n_img) / np.maximum(cnt, 1), 0.0)
        lg -= lg[cnt > 50].mean() if (cnt > 50).any() else 0
    # extreme gains (e.g. a frame looking straight into a light) are not trustworthy
    return np.clip(np.exp(lg), 0.5, 2.0)


def run(ctx):
    import torch
    cfg = ctx.cfg["colorize"]
    d = ctx.stage_dir(NAME)
    src, src_stage = ctx.latest_cloud(NAME)
    cloud = load_cloud(src)
    N = len(cloud["xyz"])
    from .mapbuild import trajectory_for
    traj = trajectory_for(ctx)
    proj = Projector(ctx, cloud, traj, cfg)
    imgs = ctx.scan().images()
    jobs = [(cam, t, f) for cam, (ts, fs) in imgs.items() if cam in proj.cams for t, f in zip(ts, fs)]
    ho = int(cfg.get("holdout_every", 0) or 0)      # evaluation only: keep every Nth image out
    if ho > 1:
        held = [j for i, j in enumerate(jobs) if i % ho == ho // 2]
        jobs = [j for i, j in enumerate(jobs) if i % ho != ho // 2]
        with open(os.path.join(d, "holdout.txt"), "w") as fh:
            fh.writelines(f"{c} {t:.6f} {f}\n" for c, t, f in held)
        log(f"holding out {len(held)} images for evaluation")
    log(f"colouring {N:,} points from {len(jobs)} images on {proj.dev}")
    dev = proj.dev
    pool = ThreadPoolExecutor(4)

    def images_iter(js):
        futs = [pool.submit(_decode, image_source(ctx, c, f), dev) for c, _, f in js[:8]]
        for k, (c, t, f) in enumerate(js):
            img = futs[k].result()
            if k + 8 < len(js):
                c2, _, f2 = js[k + 8]
                futs.append(pool.submit(_decode, image_source(ctx, c2, f2), dev))
            yield k, c, t, f, img

    # ---- pass A: visibility of every image, computed once (geometry only, no image decoding)
    # and cached compactly in host memory (12 bytes per observation) for passes B and C
    best = torch.full((N,), float("inf"), device=dev)
    cache = [None] * len(jobs)
    for k, (c, t, f) in enumerate(jobs):
        r = proj.observe(c, t, f)
        if r is None:
            continue
        idx, sc, ui, vi = r
        best.scatter_reduce_(0, idx, sc, reduce="amin")
        cache[k] = tuple(x.cpu().pin_memory() if dev.type == "cuda" else x.cpu()
                         for x in (idx.int(), sc.float(), ui.short(), vi.short()))

    def cached(k):
        if cache[k] is None:
            return None
        idx, sc, ui, vi = (x.to(dev, non_blocking=True) for x in cache[k])
        return idx.long(), sc, ui.long(), vi.long()

    # ---- pass B: exposure gains from every `gain_stride`-th image (exposure varies smoothly),
    # interpolated in time for the others
    gains = np.ones(len(jobs))
    if cfg["exposure_balance"]:
        stride = max(1, int(cfg.get("gain_stride", 3)))
        sel = list(range(0, len(jobs), stride))
        rng = np.random.default_rng(0)
        sub = torch.zeros(N, dtype=torch.bool, device=dev)
        sub[torch.as_tensor(rng.choice(N, min(N, 3_000_000), replace=False), device=dev)] = True
        oi, op, ol = [], [], []
        for k, c, t, f, img in images_iter([jobs[i] for i in sel]):
            r = cached(sel[k])
            if r is None:
                continue
            idx, _, ui, vi = r
            s_ = sub[idx]
            px = img[:, vi[s_], ui[s_]].float()
            lum = (0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2])
            oi.append(np.full(int(s_.sum()), k)); op.append(idx[s_].cpu().numpy()); ol.append(lum.cpu().numpy())
        if oi:
            g_sub = solve_gains(np.concatenate(oi), np.concatenate(op), np.concatenate(ol), len(sel))
            lg_sub = np.log(g_sub)
            for cam in {j[0] for j in jobs}:
                ks = [n for n, i in enumerate(sel) if jobs[i][0] == cam]
                ka = [i for i, j in enumerate(jobs) if j[0] == cam]
                if ks:
                    gains[ka] = np.exp(np.interp([jobs[i][1] for i in ka], [jobs[sel[n]][1] for n in ks], lg_sub[ks]))
            log(f"exposure gains ({len(sel)} images): min {gains.min():.2f} median {np.median(gains):.2f} "
                f"max {gains.max():.2f}")

    # ---- pass C: blend every view scoring within `blend_margin` of the point's best view,
    # weighted by exp(-(score - best) / blend_tau): sharp, near-axis views dominate, but a
    # single noisy/misregistered image can no longer decide a point's colour on its own.
    margin, tau = cfg.get("blend_margin", 0.15), cfg.get("blend_tau", 0.05)
    acc = torch.zeros((N, 3), dtype=torch.float32, device=dev)
    wsum = torch.zeros(N, dtype=torch.float32, device=dev)
    for k, c, t, f, img in images_iter(jobs):
        r = cached(k)
        if r is None:
            continue
        idx, sc, ui, vi = r
        cache[k] = None                                              # free host memory as we go
        rel = sc - best[idx]
        use = rel <= margin
        idx, rel, ui, vi = idx[use], rel[use], ui[use], vi[use]
        w = torch.exp(-rel / tau)
        px = img[:, vi, ui].float().T / float(gains[k])
        acc.index_add_(0, idx, px * w.unsqueeze(1))
        wsum.index_add_(0, idx, w)
        if k % 200 == 0:
            log(f"  {k}/{len(jobs)} images")
    rgb = (acc / wsum.clamp_min(1e-6).unsqueeze(1)).clamp(0, 255).round().to(torch.uint8)
    pool.shutdown()
    colored_sorted = torch.isfinite(best).cpu().numpy()
    rgb_sorted = rgb.cpu().numpy()
    inv = np.empty(N, np.int64)
    inv[proj.order] = np.arange(N)
    colored = colored_sorted[inv]
    out_rgb = rgb_sorted[inv]
    g = np.clip(cloud["intensity"].astype(np.float64) * 2, 0, 255).astype(np.uint8)
    out_rgb[~colored] = np.c_[g, g, g][~colored]                  # uncoloured -> intensity grey
    cloud["rgb"] = out_rgb
    cloud["colored"] = colored
    save_cloud(cloud, os.path.join(d, "cloud"))
    rep = {"input": src_stage, "points": N, "colored_fraction": float(colored.mean()),
           "images": len(jobs), "gain_min": float(gains.min()), "gain_max": float(gains.max())}
    write_json(os.path.join(d, "report.json"), rep)
    log(f"coloured {colored.mean() * 100:.1f}% of points")

"""DENOISE: best-measurement selection + edge-preserving surface smoothing on the GPU.

Selection: the MID-360's range noise grows with distance and every surface is measured many
times, often from far away. In each `select_voxel` cell only points measured from close to
the nearest range seen for that cell are kept (range <= max(ratio * r_min, r_min + slack)).
A cell seen only from far keeps its far points, so coverage is unchanged. On the bsse_lab
scan this alone took the floor noise from 9.5 to 4.4 mm (Lixel Studio: 4.6 mm) and improved
the fit to a CAD model, keeping ~30 % of the points.

The MID-360's range noise makes flat surfaces ~1.5 cm thick. Each point is projected onto
the plane fitted (weighted PCA) to its k nearest neighbours. The projection strength fades
from 1 to 0 as the neighbourhood stops being flat (surface variation lambda0/sum(lambda)
between sv_full and sv_none), so edges, corners and thin objects keep their shape, and
no point moves more than max_move. Repeated for a few iterations.
"""
import os

import numpy as np

from ..gpu import GridIndex, sym3_eig
from ..util import load_cloud, log, save_cloud, write_json

NAME = "denoise"


def denoise(xyz, device, k=64, cell=0.15, support_voxel=0.02, sigma=0.08, sv_full=0.04, sv_none=0.10,
            max_move=0.03, iters=2, batch=300_000, min_neighbors=12):
    """Planes are fitted over a ~`cell`-radius patch of a `support_voxel`-thinned copy of the
    cloud: in dense lidar maps the k nearest raw points span only 1-2 cm, less than the
    range noise, so a raw-kNN patch never looks planar and nothing would be smoothed."""
    import torch
    from .filter import voxel_first
    c = xyz.mean(0)
    X = torch.as_tensor(xyz - c, dtype=torch.float32, device=device)
    X0 = X.clone()
    moved_frac = []
    for it in range(iters):
        S = X[torch.as_tensor(voxel_first(X, support_voxel, device), device=device)]
        g = GridIndex(S, cell, cap=64)
        Xn = X.clone()
        nmoved = 0
        for s in range(0, len(X), batch):
            q = torch.arange(s, min(s + batch, len(X)), device=device)
            d, idx = g.knn(Q=X[q], k=k, exclude_self=False)
            ok = idx >= 0
            P = S[idx.clamp_min(0)]                                    # B,k,3
            w = torch.exp(-(d / sigma) ** 2) * ok                      # Gaussian weights
            ws = w.sum(1, keepdim=True).clamp_min(1e-12)
            mu = (P * w.unsqueeze(2)).sum(1) / ws
            D = (P - mu.unsqueeze(1)) * w.unsqueeze(2).sqrt()
            C = D.transpose(1, 2) @ D / ws.unsqueeze(2)
            ev, n = sym3_eig(C.double())
            ev, n = ev.float(), n.float()
            sv = ev[:, 0] / ev.sum(1).clamp_min(1e-12)
            strength = ((sv_none - sv) / (sv_none - sv_full)).clamp(0, 1)
            strength = torch.where(ok.sum(1) >= min_neighbors, strength, torch.zeros_like(strength))
            off = ((X[q] - mu) * n).sum(1)
            step = (off * strength).unsqueeze(1) * n
            Xn[q] = X[q] - step
            nmoved += int((strength > 0).sum())
        # never let a point wander further than max_move from where it was measured
        tot = Xn - X0
        nrm = tot.norm(dim=1, keepdim=True)
        X = X0 + tot * (max_move / nrm.clamp_min(1e-12)).clamp(max=1.0)
        moved_frac.append(nmoved / len(X))
        log(f"  denoise iter {it + 1}: {moved_frac[-1] * 100:.1f}% of points on smooth surfaces")
    disp = (X - X0).norm(dim=1).cpu().numpy()
    return X.cpu().numpy().astype(np.float64) + c, disp, moved_frac


def denoise_bilateral(xyz, device, k=96, cell=0.25, support_voxel=0.02, sigma=0.12, sigma_n=0.15,
                      sigma_p=0.03, sv_full=0.04, sv_none=0.10, max_move=0.03, iters=2, batch=200_000,
                      min_neighbors=12):
    """Edge-aware variant: a point's plane is fitted only from neighbours on the same surface -
    weights fall off with distance, with normal disagreement (1 - |n_i . n_j|, scale sigma_n) and with
    distance from the point's tangent plane (sigma_p) - so large patches do not round corners."""
    import torch
    from .filter import voxel_first

    def fit(P, w):
        ws = w.sum(1, keepdim=True).clamp_min(1e-12)
        mu = (P * w.unsqueeze(2)).sum(1) / ws
        D = (P - mu.unsqueeze(1)) * w.unsqueeze(2).sqrt()
        C = D.transpose(1, 2) @ D / ws.unsqueeze(2)
        ev, n = sym3_eig(C.double())
        return mu, n.float(), (ev[:, 0] / ev.sum(1).clamp_min(1e-12)).float()

    c = xyz.mean(0)
    X = torch.as_tensor(xyz - c, dtype=torch.float32, device=device)
    X0 = X.clone()
    moved_frac = []
    for it in range(iters):
        S = X[torch.as_tensor(voxel_first(X, support_voxel, device), device=device)]
        g = GridIndex(S, cell, cap=64)
        nS = torch.zeros_like(S)                                   # support normals (plain fit, smaller patch)
        gs = GridIndex(S, 0.10, cap=48)
        for s0 in range(0, len(S), batch):
            q = torch.arange(s0, min(s0 + batch, len(S)), device=device)
            d, idx = gs.knn(q, k=32, exclude_self=False)
            w = torch.exp(-(d / 0.06) ** 2) * (idx >= 0)
            _, nS[q], _ = fit(S[idx.clamp_min(0)], w)
        Xn = X.clone()
        nmoved = 0
        for s0 in range(0, len(X), batch):
            q = torch.arange(s0, min(s0 + batch, len(X)), device=device)
            d, idx = g.knn(Q=X[q], k=k, exclude_self=False)
            ok = idx >= 0
            P = S[idx.clamp_min(0)]
            w0 = torch.exp(-(d / sigma) ** 2) * ok
            _, n0, _ = fit(P, w0)                                  # this point's own normal estimate
            agree = 1 - (nS[idx.clamp_min(0)] * n0.unsqueeze(1)).sum(2).abs()
            off = ((P - X[q].unsqueeze(1)) * n0.unsqueeze(1)).sum(2)
            w = w0 * torch.exp(-(agree / sigma_n) ** 2) * torch.exp(-(off / sigma_p) ** 2)
            mu, n, sv = fit(P, w)
            strength = ((sv_none - sv) / (sv_none - sv_full)).clamp(0, 1)
            strength = torch.where((w > 0.05).sum(1) >= min_neighbors, strength, torch.zeros_like(strength))
            step = (((X[q] - mu) * n).sum(1) * strength).unsqueeze(1) * n
            Xn[q] = X[q] - step
            nmoved += int((strength > 0).sum())
        tot = Xn - X0
        X = X0 + tot * (max_move / tot.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
        moved_frac.append(nmoved / len(X))
        log(f"  bilateral denoise iter {it + 1}: {moved_frac[-1] * 100:.1f}% of points smoothed")
    disp = (X - X0).norm(dim=1).cpu().numpy()
    return X.cpu().numpy().astype(np.float64) + c, disp, moved_frac


PRESETS = {"strong": {"k": 96, "cell": 0.25, "support_voxel": 0.03, "sigma": 0.12}}


def select_best(xyz, rng_m, device, voxel=0.10, ratio=1.25, slack=0.5):
    """Mask of points measured from close to the nearest range seen in their voxel."""
    import torch
    from ..gpu import hash3
    X = torch.as_tensor(xyz - xyz.mean(0), dtype=torch.float32, device=device)
    r = torch.as_tensor(rng_m, dtype=torch.float32, device=device)
    _, inv = torch.unique(hash3(torch.floor(X / voxel).long()), return_inverse=True)
    rmin = torch.full((int(inv.max()) + 1,), float("inf"), device=device).scatter_reduce_(0, inv, r, reduce="amin")
    return (r <= torch.maximum(rmin * ratio, rmin + slack)[inv]).cpu().numpy()


def run(ctx):
    cfg = dict(ctx.cfg["denoise"])
    cfg.update(PRESETS.get(cfg.get("preset", "normal"), {}))
    d = ctx.stage_dir(NAME)
    src, src_stage = ctx.latest_cloud(NAME)
    cloud = load_cloud(src)
    n_in = len(cloud["xyz"])
    if cfg.get("select", True) and "frame" in cloud:
        origins = np.load(os.path.join(ctx.stage_dir("mapbuild", create=False), "frame_origin.npy"))
        rng_m = np.linalg.norm(cloud["xyz"] - origins[cloud["frame"]], axis=1)
        keep = select_best(cloud["xyz"], rng_m, ctx.device, cfg.get("select_voxel", 0.10),
                           cfg.get("select_ratio", 1.25), cfg.get("select_slack", 0.5))
        cloud = {k: v[keep] for k, v in cloud.items()}
        log(f"best-measurement selection keeps {keep.mean() * 100:.0f}% ({keep.sum():,} of {n_in:,} points)")
    if cfg.get("preset") == "off":
        save_cloud(cloud, os.path.join(d, "cloud"))
        write_json(os.path.join(d, "report.json"), {"input": src_stage, "preset": "off", "points_in": n_in,
                                                    "points": int(len(cloud["xyz"]))})
        log("denoise smoothing off")
        return
    if cfg.get("preset") == "sharp":
        # edge-aware variant: thinner walls and flatter floors, slightly less shape-faithful
        xyz, disp, mf = denoise_bilateral(cloud["xyz"], ctx.device)
    else:
        xyz, disp, mf = denoise(cloud["xyz"], ctx.device, k=cfg["k"], cell=cfg["cell"],
                                support_voxel=cfg.get("support_voxel", 0.01), sigma=cfg["sigma"],
                                sv_full=cfg["sv_full"], sv_none=cfg["sv_none"], max_move=cfg["max_move"],
                                iters=cfg["iters"])
    cloud["xyz"] = xyz
    save_cloud(cloud, os.path.join(d, "cloud"))
    rep = {"input": src_stage, "preset": cfg.get("preset"), "points_in": n_in, "points": int(len(xyz)),
           "smoothed_fraction": mf,
           "move_median_mm": float(np.median(disp) * 1000), "move_p95_mm": float(np.percentile(disp, 95) * 1000),
           "move_max_mm": float(disp.max() * 1000)}
    write_json(os.path.join(d, "report.json"), rep)
    log(f"denoise: median move {rep['move_median_mm']:.1f} mm, p95 {rep['move_p95_mm']:.1f} mm")

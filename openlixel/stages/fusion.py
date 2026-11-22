"""MAPFUSION: merge several processed scans into one map.

Maps from GLIM are gravity aligned, so scans differ by x, y, z and yaw:
  coarse: for each yaw (1 deg steps) the bird's-eye occupancy of the moving map is
          cross-correlated (FFT, GPU) with the reference -> best yaw, x, y; z from floors
  fine:   multi-scale robust point-to-point ICP (6-DoF) with GPU grid nearest neighbours
"""
import json
import os

import numpy as np

from ..util import load_cloud, log, save_cloud, write_json, write_las

NAME = "fusion"


def _latest_cloud(work):
    cands = sorted(os.listdir(work))
    for pref in ("upsample", "colorize", "denoise", "filter", "dynamic", "mapbuild"):
        for c in cands:
            if c.endswith("_" + pref) and os.path.isdir(os.path.join(work, c, "cloud")):
                return os.path.join(work, c, "cloud")
    raise RuntimeError(f"no cloud in {work}")


def _bev(xyz, lo, cell, shape):
    import torch
    ij = torch.floor((xyz[:, :2] - lo) / cell).long()
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
    img = torch.zeros(shape, device=xyz.device)
    img.index_put_((ij[ok, 0], ij[ok, 1]), torch.ones(int(ok.sum()), device=xyz.device), accumulate=True)
    return (img > 0).float()


def coarse_align(src, tgt, device, cell=0.2):
    """-> 4x4 aligning src (N,3 numpy) onto tgt, searching yaw + BEV translation."""
    import torch
    S = torch.as_tensor(src, device=device, dtype=torch.float32)
    T = torch.as_tensor(tgt, device=device, dtype=torch.float32)
    sc, tc = S.mean(0), T.mean(0)
    S0, T0 = S - sc, T - tc
    ext = float(max(S0[:, :2].abs().max(), T0[:, :2].abs().max())) * 2 + 4
    n = int(2 ** np.ceil(np.log2(ext / cell)))
    lo = torch.tensor([-n * cell / 2] * 2, device=device)
    TB = torch.fft.rfft2(_bev(T0, lo, cell, (n, n)))
    best = (-1, 0, 0, 0)
    for deg in range(0, 360, 1):
        a = np.radians(deg)
        Rz = torch.tensor([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]],
                          device=device, dtype=torch.float32)
        SB = torch.fft.rfft2(_bev(S0 @ Rz.T, lo, cell, (n, n)))
        cc = torch.fft.irfft2(TB * SB.conj(), s=(n, n))
        v, i = cc.flatten().max(0)
        if float(v) > best[0]:
            dx, dy = divmod(int(i), n)
            dx = dx - n if dx > n // 2 else dx
            dy = dy - n if dy > n // 2 else dy
            best = (float(v), deg, dx * cell, dy * cell)
    _, deg, dx, dy = best
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    M = np.eye(4)
    M[:3, :3] = R
    sc, tc = sc.cpu().numpy(), tc.cpu().numpy()
    M[:3, 3] = tc + np.array([dx, dy, 0]) - R @ sc
    moved_z = (src @ R.T + M[:3, 3])[:, 2]
    M[2, 3] += np.percentile(tgt[:, 2], 3) - np.percentile(moved_z, 3)     # align floors
    log(f"  coarse: yaw {deg} deg, shift ({dx:.2f}, {dy:.2f}) m, overlap score {best[0]:.0f}")
    return M


def grid_nn(src, tgt_t, tgt_uniq, tgt_table, cell, device):
    """Nearest target point for each src point (grid search over 27 cells)."""
    import torch
    from .filter import _hash
    kk = torch.floor(src / cell).long()
    offs = torch.tensor([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)], device=device)
    nk = _hash((kk.unsqueeze(1) + offs).reshape(-1, 3))
    pos = torch.searchsorted(tgt_uniq, nk).clamp(max=len(tgt_uniq) - 1)
    cid = torch.where(tgt_uniq[pos] == nk, pos, torch.full_like(pos, -1)).view(len(src), 27)
    cand = torch.where(cid.unsqueeze(2) >= 0, tgt_table[cid.clamp_min(0)], -1).view(len(src), -1)
    dist = (tgt_t[cand.clamp_min(0)] - src.unsqueeze(1)).norm(dim=2)
    dist = torch.where(cand >= 0, dist, torch.full_like(dist, float("inf")))
    d, j = dist.min(1)
    return d, cand.gather(1, j.unsqueeze(1)).squeeze(1)


def _index(tgt, cell, cap, device):
    import torch
    from .filter import _hash
    h = _hash(torch.floor(tgt / cell).long())
    order = torch.argsort(h)
    hs = h[order]
    uniq, counts = torch.unique_consecutive(hs, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    cell_of = torch.repeat_interleave(torch.arange(len(uniq), device=device), counts)
    slot = torch.arange(len(tgt), device=device) - starts[cell_of]
    keep = slot < cap
    table = torch.full((len(uniq), cap), -1, dtype=torch.int64, device=device)
    table[cell_of[keep], slot[keep]] = order[keep]
    return uniq, table


def icp(src, tgt, M0, device, scales=(0.5, 0.25, 0.1, 0.05), iters=15):
    import torch
    from .filter import voxel_first
    M = torch.as_tensor(M0, device=device, dtype=torch.float64)
    for cell in scales:
        s = torch.as_tensor(src[voxel_first(src, cell, device)], device=device, dtype=torch.float64)
        t = torch.as_tensor(tgt[voxel_first(tgt, cell / 2, device)], device=device, dtype=torch.float64)
        uniq, table = _index(t, cell * 2, 16, device)
        for _ in range(iters):
            p = s @ M[:3, :3].T + M[:3, 3]
            d, j = grid_nn(p, t, uniq, table, cell * 2, device)
            ok = torch.isfinite(d)
            w = torch.where(d < cell, torch.ones_like(d), cell / d.clamp_min(1e-9)) * ok   # Huber
            if w.sum() < 50:
                break
            P, Q, W = p[ok], t[j[ok]], w[ok].unsqueeze(1)
            mp, mq = (P * W).sum(0) / W.sum(), (Q * W).sum(0) / W.sum()
            H = ((P - mp) * W).T @ (Q - mq)
            U, _, Vt = torch.linalg.svd(H)
            S = torch.eye(3, device=device, dtype=torch.float64)
            S[2, 2] = torch.sign(torch.det(Vt.T @ U.T))
            R = Vt.T @ S @ U.T
            dM = torch.eye(4, device=device, dtype=torch.float64)
            dM[:3, :3] = R
            dM[:3, 3] = mq - R @ mp
            M = dM @ M
            if float((dM[:3, 3]).norm()) < cell * 0.01:
                break
        fit = float((d < cell).float().mean())
        log(f"  ICP @ {cell} m: inlier fraction {fit:.3f}")
    return M.cpu().numpy(), fit


def fuse(works, out, cfg):
    from ..util import get_device
    dev = get_device(cfg.get("device", "auto"))
    os.makedirs(out, exist_ok=True)
    clouds = [load_cloud(_latest_cloud(w)) for w in works]
    ref = clouds[0]["xyz"]
    from .filter import voxel_first
    ref_s = ref[voxel_first(ref, 0.1, dev)]
    transforms = {works[0]: np.eye(4).tolist()}
    merged = {k: [v] for k, v in clouds[0].items() if k in ("xyz", "intensity", "rgb", "cls", "time")}
    for w, c in zip(works[1:], clouds[1:]):
        log(f"aligning {w}")
        src_s = c["xyz"][voxel_first(c["xyz"], 0.1, dev)]
        M0 = coarse_align(src_s, ref_s, dev)
        M, fit = icp(src_s, ref_s, M0, dev)
        if fit < 0.3:
            log(f"  WARNING: low overlap ({fit:.2f}) - check this alignment")
        transforms[w] = M.tolist()
        xyz = c["xyz"] @ M[:3, :3].T + M[:3, 3]
        for k in merged:
            merged[k].append(xyz if k == "xyz" else c.get(k, np.zeros(len(xyz), merged[k][0].dtype)))
    fused = {k: np.concatenate(v) for k, v in merged.items()}
    voxel = cfg.get("export", {}).get("voxel", 0) or 0.005
    keep = voxel_first(fused["xyz"], voxel, dev)
    fused = {k: v[keep] for k, v in fused.items()}
    write_las(os.path.join(out, "fused_map.las"), fused)
    with open(os.path.join(out, "transforms.json"), "w") as f:
        json.dump(transforms, f, indent=2)
    log(f"fused {len(works)} scans -> {len(fused['xyz']):,} points in {out}/fused_map.las")
    write_fused_outputs(out, works, transforms, len(fused["xyz"]))


def write_fused_outputs(out, works, transforms, n_points):
    """output/ layout (summary.json, merged trajectory) so `openlixel publish` / the viewer work on fused maps."""
    from ..util import Trajectory
    od = os.path.join(out, "output")
    os.makedirs(od, exist_ok=True)
    m = os.path.join(od, "map.las")
    if not os.path.exists(m):
        os.replace(os.path.join(out, "fused_map.las"), m)
        os.symlink(os.path.relpath(m, out), os.path.join(out, "fused_map.las"))   # old path keeps working
    parts = []
    for w in works:                                   # each scan's path, placed in the fused frame
        tp = os.path.join(w, "output", "trajectory.txt")
        if os.path.exists(tp):
            M = np.array(transforms.get(w, np.eye(4).tolist()))
            tr = Trajectory.load_tum(tp)
            parts.append(Trajectory(tr.t, tr.p @ M[:3, :3].T + M[:3, 3], tr.q))
    if parts:
        t = np.concatenate([p.t for p in parts]); p = np.concatenate([p.p for p in parts]); q = np.concatenate([p.q for p in parts])
        Trajectory(t, p, q).save_tum(os.path.join(od, "trajectory.txt"))
    write_json(os.path.join(od, "summary.json"), {"files": {"map": m}, "points": int(n_points), "source_stage": "fuse",
                                                 "fused_from": works, "georeferenced": False, "crs_epsg": None})

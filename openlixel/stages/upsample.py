"""Stage 9 - UPSAMPLE (optional): surface-aware densification on the GPU.

Points are grouped in voxels; voxels whose points are planar (PCA) but sparse get extra
points sampled on the fitted local plane, inside the footprint of the existing points.
New points inherit colour/intensity/class from their nearest original point.
"""
import os

import numpy as np

from ..util import load_cloud, log, save_cloud, write_json

NAME = "upsample"


def run(ctx):
    import torch
    cfg = ctx.cfg["upsample"]
    d = ctx.stage_dir(NAME)
    src, src_stage = ctx.latest_cloud(NAME)
    cloud = load_cloud(src)
    dev = ctx.device
    res = cfg["voxel"] * 4                       # analysis cell
    target = int(round((res / cfg["voxel"]) ** 2))   # wanted points per planar cell
    X = torch.as_tensor(cloud["xyz"], device=dev)
    o = X.min(0).values
    k = torch.floor((X - o) / res).long()
    h = (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]
    uniq, inv, cnt = torch.unique(h, return_inverse=True, return_counts=True)
    M = len(uniq)
    s1 = torch.zeros((M, 3), device=dev, dtype=X.dtype).index_add_(0, inv, X - o)
    mu = s1 / cnt.unsqueeze(1)
    D = X - o - mu[inv]
    C = torch.zeros((M, 3, 3), device=dev, dtype=X.dtype)
    C.index_add_(0, inv, D.unsqueeze(2) * D.unsqueeze(1))
    C /= cnt.view(-1, 1, 1).clamp_min(1)
    # only sparse cells with enough points are candidates; eigh in chunks (cuSOLVER's
    # batched solver rejects batches of millions of matrices)
    cand = torch.nonzero((cnt >= 5) & (cnt < target)).squeeze(1)
    ev = torch.zeros((M, 3), device=dev, dtype=X.dtype)
    evec = torch.zeros((M, 3, 3), device=dev, dtype=X.dtype)
    # 3x3 eigen-decompositions on the CPU: fast and robust (cuSOLVER's batched solver
    # rejects some large batches with CUSOLVER_STATUS_INVALID_VALUE)
    for s in range(0, len(cand), 1_000_000):
        c = cand[s:s + 1_000_000]
        w, v = np.linalg.eigh(C[c].cpu().numpy())   # ascending
        ev[c] = torch.as_tensor(w, device=dev)
        evec[c] = torch.as_tensor(v, device=dev)
    planarity = (ev[:, 1] - ev[:, 0]) / ev[:, 2].clamp_min(1e-12)
    sel = torch.zeros(M, dtype=torch.bool, device=dev)
    sel[cand] = planarity[cand] > cfg["min_planarity"]
    cells = torch.nonzero(sel).squeeze(1)
    need = (target - cnt[cells]).clamp(max=target)
    max_new = int(cfg["max_new_ratio"] * len(X))
    if need.sum() > max_new:
        need = (need.float() * max_new / need.sum()).long()
    log(f"{len(cells):,} sparse planar cells, adding {int(need.sum()):,} points")
    cid = torch.repeat_interleave(cells, need)
    g = torch.Generator(device=dev).manual_seed(0)
    # sample in the plane within the cell's 2-sigma footprint
    a = torch.randn(len(cid), device=dev, generator=g, dtype=X.dtype) * ev[cid, 2].clamp_min(0).sqrt()
    b = torch.randn(len(cid), device=dev, generator=g, dtype=X.dtype) * ev[cid, 1].clamp_min(0).sqrt()
    new = o + mu[cid] + a.unsqueeze(1) * evec[cid, :, 2] + b.unsqueeze(1) * evec[cid, :, 1]
    new_np = new.cpu().numpy()
    from scipy.spatial import cKDTree
    _, j = cKDTree(cloud["xyz"]).query(new_np, workers=-1)
    out = {}
    for kk, v in cloud.items():
        out[kk] = np.concatenate([v, new_np if kk == "xyz" else v[j]])
    save_cloud(out, os.path.join(d, "cloud"))
    write_json(os.path.join(d, "report.json"), {"input": src_stage, "added": int(len(new_np)),
                                                "points": int(len(out["xyz"]))})

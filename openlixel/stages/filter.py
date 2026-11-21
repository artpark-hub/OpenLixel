"""Stage 8 - FILTER: noise removal + ground classification.

  1. voxel-density outlier test on the GPU (spatial hashing: points whose 3x3x3 voxel
     neighbourhood holds fewer than N points are noise),
  2. statistical outlier removal (mean kNN distance > mean + k*std), GPU kNN via Open3D
     when it has CUDA, else a multithreaded KD-tree,
  3. ground segmentation with Patchwork++ on every scan, in a gravity-aligned frame
     centred on the sensor (GLIM's world frame is gravity aligned).
ASPRS classes: 1 unclassified, 2 ground, 7 noise.
"""
import os

import numpy as np

from ..util import load_cloud, log, save_cloud, write_json

NAME = "filter"

_P1, _P2, _P3 = 73856093, 19349663, 83492791


def _keys(xyz_t, res, torch):
    k = torch.floor(xyz_t / res).to(torch.int64)
    return k


def _hash(k):
    # 21 bits per axis (+-1M voxels) packed in an int64: exact, no collisions in range
    off = 1 << 20
    return ((k[:, 0] + off) << 42) | ((k[:, 1] + off) << 21) | (k[:, 2] + off)


def voxel_first(xyz, res, device):
    """Index of the first point in every occupied voxel (GPU)."""
    import torch
    x = torch.as_tensor(xyz, device=device)
    h = _hash(_keys(x - x.min(0).values, res, torch))
    uniq, inv = torch.unique(h, return_inverse=True)
    first = torch.full((len(uniq),), len(h), dtype=torch.int64, device=device)
    first.scatter_reduce_(0, inv, torch.arange(len(h), device=device), reduce="amin")
    return np.sort(first.cpu().numpy())


def voxel_density_outliers(xyz, res, min_neighbors, device):
    """True for points whose 27-voxel neighbourhood holds < min_neighbors points."""
    import torch
    x = torch.as_tensor(xyz, device=device)
    k = _keys(x - x.min(0).values + res, res, torch)
    h = _hash(k)
    uniq, inv, cnt = torch.unique(h, return_inverse=True, return_counts=True)
    vk = torch.stack([(uniq >> 42) & 0x1FFFFF, (uniq >> 21) & 0x1FFFFF, uniq & 0x1FFFFF], 1) - (1 << 20)
    total = torch.zeros_like(cnt)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                nh = _hash(vk + torch.tensor([dx, dy, dz], device=device))
                pos = torch.searchsorted(uniq, nh).clamp(max=len(uniq) - 1)
                total += torch.where(uniq[pos] == nh, cnt[pos], torch.zeros_like(cnt))
    return (total[inv] < min_neighbors).cpu().numpy()


def grid_knn_meandist(xyz, k, device, cell=0.1, cap=32, batch=150_000):
    """Mean distance to the k nearest neighbours, on the GPU. Points are bucketed in a
    spatial hash; each query looks at up to `cap` points in each of its 27 neighbour cells
    (exact whenever the k-th neighbour is within one cell and cells hold <= cap points;
    isolated points get a large distance, which is what outlier removal needs)."""
    import torch
    X = torch.as_tensor(xyz - xyz.mean(0), dtype=torch.float32, device=device)
    N = len(X)
    kk = torch.floor(X / cell).to(torch.int64)
    h = _hash(kk)
    order = torch.argsort(h)
    hs = h[order]
    uniq, counts = torch.unique_consecutive(hs, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    cell_of = torch.repeat_interleave(torch.arange(len(uniq), device=device), counts)
    slot = torch.arange(N, device=device) - starts[cell_of]
    keep = slot < cap
    table = torch.full((len(uniq), cap), -1, dtype=torch.int64, device=device)
    table[cell_of[keep], slot[keep]] = order[keep]
    offs = torch.tensor([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)],
                        device=device)
    out = torch.empty(N, dtype=torch.float32, device=device)
    far = torch.tensor(3.0 * cell, device=device)
    for s in range(0, N, batch):
        q = torch.arange(s, min(s + batch, N), device=device)
        nk = _hash((kk[q].unsqueeze(1) + offs).reshape(-1, 3))
        pos = torch.searchsorted(uniq, nk).clamp(max=len(uniq) - 1)
        cid = torch.where(uniq[pos] == nk, pos, torch.full_like(pos, -1)).view(len(q), 27)
        cand = torch.where(cid.unsqueeze(2) >= 0, table[cid.clamp_min(0)], -1).view(len(q), -1)
        valid = (cand >= 0) & (cand != q.unsqueeze(1))
        dist = (X[cand.clamp_min(0)] - X[q].unsqueeze(1)).norm(dim=2)
        dist = torch.where(valid, dist, torch.full_like(dist, float("inf")))
        kn = torch.topk(dist, k, dim=1, largest=False).values
        out[q] = torch.where(torch.isfinite(kn), kn, far).mean(1)
    return out.cpu().numpy()


def sor_outliers(xyz, k, std_mul, device):
    """Statistical outlier removal. Returns boolean noise mask."""
    md = None
    if device.type == "cuda":
        md = grid_knn_meandist(xyz, k, device)
        log("  SOR: GPU grid kNN")
    if md is None:
        from scipy.spatial import cKDTree
        c = xyz - xyz.mean(0)
        tree = cKDTree(c)
        md = np.empty(len(xyz), np.float32)
        B = 4_000_000
        for s in range(0, len(xyz), B):
            d, _ = tree.query(c[s:s + B], k + 1, workers=-1)
            md[s:s + B] = d[:, 1:].mean(1)
    mu, sd = float(md.mean()), float(md.std())
    return md > mu + std_mul * sd


def ground_patchwork(cloud, origins, sensor_height=None):
    """Patchwork++ per scan. Returns boolean ground mask."""
    import pypatchworkpp
    params = pypatchworkpp.Parameters()
    params.verbose = False
    params.min_range = 0.5          # default 2.7 m (car roof) would drop most indoor floor
    params.max_range = 40.0
    if sensor_height:
        params.sensor_height = float(sensor_height)
    pp = pypatchworkpp.patchworkpp(params)
    ground = np.zeros(len(cloud["xyz"]), bool)
    frames = cloud["frame"]
    order = np.argsort(frames, kind="stable")
    bounds = np.flatnonzero(np.diff(frames[order])) + 1
    for grp in np.split(order, bounds):
        if len(grp) < 100:
            continue
        f = frames[grp[0]]
        local = cloud["xyz"][grp] - origins[f]                        # gravity aligned, sensor centred
        pts = np.c_[local, cloud["intensity"][grp].astype(np.float64)]
        pp.estimateGround(pts)
        gi = np.asarray(pp.getGroundIndices()) if hasattr(pp, "getGroundIndices") else None
        if gi is not None and len(gi):
            ground[grp[gi.astype(np.int64)]] = True
        elif gi is None:
            g = pp.getGround()
            if len(g):
                from scipy.spatial import cKDTree
                d, j = cKDTree(local).query(np.asarray(g)[:, :3])
                ground[grp[j[d < 1e-4]]] = True
    return ground


def ground_dtm(xyz, origins, cell=0.5, tol=0.10, layer=0.10, min_frac=0.003, min_pts=6,
               windows=(1, 2, 4, 8, 16), dh0=0.2, slope=0.2, dh_max=2.5):
    """Map-level ground: per-cell lowest dense layer, then a progressive morphological
    filter (Zhang et al. 2003) removes objects (furniture, cars) whose footprint is smaller
    than the growing window; points within `tol` of the resulting DTM are ground.
    Returns (ground mask, dtm, lo, cell, scanner height above the DTM)."""
    from scipy import ndimage
    rng = np.random.default_rng(0)
    s = xyz[rng.choice(len(xyz), min(len(xyz), 8_000_000), replace=False)]
    lo = np.minimum(s[:, :2].min(0), origins[:, :2].min(0)) - cell
    ij = np.floor((s[:, :2] - lo) / cell).astype(np.int64)
    shape = np.maximum(ij.max(0), np.floor((origins[:, :2] - lo) / cell).astype(np.int64).max(0)) + 2
    lin = ij[:, 0] * shape[1] + ij[:, 1]
    key = lin * 10_000.0 + (s[:, 2] - s[:, 2].min())   # sort by cell, then height
    order = np.argsort(key)
    key, lin_s, z_s = key[order], lin[order], s[order, 2]
    cnt = np.searchsorted(key, key + layer, side="right") - np.arange(len(key))
    starts = np.flatnonzero(np.r_[True, lin_s[1:] != lin_s[:-1]])
    csize = np.diff(np.r_[starts, len(lin_s)])
    need = np.maximum(min_pts, (min_frac * csize).astype(np.int64))
    ok = cnt >= np.repeat(need, csize)
    first = np.minimum.reduceat(np.where(ok, np.arange(len(ok)), len(ok)), starts)
    floor = np.full(shape[0] * shape[1], np.nan)
    has = first < np.r_[starts[1:], len(ok)]
    floor[lin_s[starts[has]]] = z_s[first[has]]
    F = floor.reshape(shape)
    valid = np.isfinite(F)
    if not valid.any():
        return np.zeros(len(xyz), bool), None, lo, cell, None
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    Z = F[tuple(idx)]
    w_prev = 0.0
    for w in windows:
        n = max(3, int(round(w / cell)) | 1)
        O = ndimage.grey_opening(Z, size=(n, n))
        dh = min(dh_max, dh0 + slope * (w - w_prev))
        Z = np.where(Z - O > dh, O, Z)
        w_prev = w
    dtm = ndimage.median_filter(Z, size=3)
    g = (xyz[:, :2] - lo) / cell - 0.5
    i0 = np.clip(np.floor(g).astype(np.int64), 0, np.array(shape) - 2)
    f = np.clip(g - i0, 0, 1)
    z00 = dtm[i0[:, 0], i0[:, 1]]; z10 = dtm[i0[:, 0] + 1, i0[:, 1]]
    z01 = dtm[i0[:, 0], i0[:, 1] + 1]; z11 = dtm[i0[:, 0] + 1, i0[:, 1] + 1]
    zg = (z00 * (1 - f[:, 0]) * (1 - f[:, 1]) + z10 * f[:, 0] * (1 - f[:, 1])
          + z01 * (1 - f[:, 0]) * f[:, 1] + z11 * f[:, 0] * f[:, 1])
    oi = np.clip(np.floor((origins[:, :2] - lo) / cell).astype(np.int64), 0, np.array(shape) - 1)
    h = float(np.median(origins[:, 2] - dtm[oi[:, 0], oi[:, 1]]))
    return np.abs(xyz[:, 2] - zg) < tol, dtm, lo, cell, h


def estimate_sensor_height(cloud, origins, cell=0.5):
    """Median height of the scanner above the floor under it. The floor comes from the
    whole map (a scanner looking mostly upward barely sees the floor at its own feet):
    per 2D cell, the 5th-percentile point height."""
    xyz = cloud["xyz"]
    rng = np.random.default_rng(0)
    s = xyz[rng.choice(len(xyz), min(len(xyz), 4_000_000), replace=False)]
    lo = s[:, :2].min(0)
    ij = np.floor((s[:, :2] - lo) / cell).astype(np.int64)
    key = ij[:, 0] * 1_000_003 + ij[:, 1]
    order = np.lexsort((s[:, 2], key))
    key_s, z_s = key[order], s[order, 2]
    starts = np.flatnonzero(np.r_[True, key_s[1:] != key_s[:-1]])
    counts = np.diff(np.r_[starts, len(key_s)])
    floor = {int(key_s[b]): float(z_s[b + int(c * 0.05)]) for b, c in zip(starts, counts) if c >= 20}
    hs = []
    for o in origins[:: max(1, len(origins) // 300)]:
        i, j = np.floor((o[:2] - lo) / cell).astype(np.int64)
        zs = [floor.get(int((i + di) * 1_000_003 + (j + dj))) for di in (-1, 0, 1) for dj in (-1, 0, 1)]
        zs = [z for z in zs if z is not None]
        if zs:
            hs.append(o[2] - min(zs))
    hs = [h for h in hs if 0.2 < h < 4.0]
    return float(np.median(hs)) if hs else None


def run(ctx):
    cfg = ctx.cfg["filter"]
    d = ctx.stage_dir(NAME)
    src, src_stage = ctx.latest_cloud(NAME)
    cloud = load_cloud(src)
    n0 = len(cloud["xyz"])
    dev = ctx.device
    noise = np.zeros(n0, bool)
    rep = {"input": src_stage, "points_in": n0}
    if cfg["outlier"]:
        m = voxel_density_outliers(cloud["xyz"], cfg["voxel"], cfg["min_neighbors"], dev)
        noise |= m
        rep["density_outliers"] = int(m.sum())
        log(f"density outliers: {m.sum():,}")
    if cfg["sor"]:
        keep = np.flatnonzero(~noise)
        m = sor_outliers(cloud["xyz"][keep], cfg["sor_k"], cfg["sor_std"], dev)
        noise[keep[m]] = True
        rep["sor_outliers"] = int(m.sum())
        log(f"SOR outliers: {m.sum():,}")
    cls = np.ones(n0, np.uint8)
    cls[noise] = 7
    if cfg["ground"]:
        origins = np.load(os.path.join(ctx.stage_dir("mapbuild", create=False), "frame_origin.npy"))
        keep = np.flatnonzero(~noise)
        g_dtm, dtm, lo, cell, h = ground_dtm(cloud["xyz"][keep], origins, tol=cfg.get("ground_tol", 0.10))
        if h:
            rep["sensor_height_m"] = h
            log(f"scanner carried ~{h:.2f} m above ground")
        g = np.zeros(n0, bool)
        if cfg.get("ground_method", "dtm") == "patchwork":
            try:
                g = ground_patchwork(cloud, origins, rep.get("sensor_height_m"))
            except ImportError:
                log("pypatchworkpp not installed -> using DTM ground")
                g[keep] = g_dtm
        else:
            g[keep] = g_dtm
        cls[g & ~noise] = 2
        rep["ground"] = int((g & ~noise).sum())
        log(f"ground points: {rep['ground']:,} ({rep['ground'] / n0 * 100:.1f}%)")
    cloud["cls"] = cls
    if cfg["drop_noise"]:
        cloud = {k: v[~noise] for k, v in cloud.items()}
    rep["points_out"] = int(len(cloud["xyz"]))
    save_cloud(cloud, os.path.join(d, "cloud"))
    write_json(os.path.join(d, "report.json"), rep)
    log(f"filter: {n0:,} -> {rep['points_out']:,} points")

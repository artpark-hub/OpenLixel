"""Extra - MESH: GPU TSDF fusion of the lidar rays + marching cubes -> coloured PLY.

For every point, samples are taken along its ray (sensor -> point) within +-sdf_trunc of
the surface; each sample adds its signed distance to a sparse voxel grid (spatial hash,
GPU). Iso-surface extraction runs per block with scikit-image's marching cubes; vertex
colours come from the nearest coloured map point.
"""
import os

import numpy as np

from ..util import load_cloud, log, write_json

NAME = "mesh"


def _hash(k):
    off = 1 << 20
    return ((k[:, 0] + off) << 42) | ((k[:, 1] + off) << 21) | (k[:, 2] + off)


def _unhash(h):
    off = 1 << 20
    import torch
    return torch.stack([(h >> 42) & 0x1FFFFF, (h >> 21) & 0x1FFFFF, h & 0x1FFFFF], 1) - off


def tsdf_fuse(xyz, origin, voxel, trunc, device, batch=2_000_000, merge_every=150_000_000):
    hash_keys = _hash
    import torch
    n = int(np.ceil(trunc / voxel))
    steps = torch.arange(-n, n + 1, device=device, dtype=torch.float32) * voxel   # + = behind surface
    keys = torch.empty(0, dtype=torch.int64, device=device)
    sdf = torch.empty(0, dtype=torch.float32, device=device)
    w = torch.empty(0, dtype=torch.float32, device=device)
    pk, ps, pw, pend = [], [], [], 0

    def merge():
        nonlocal keys, sdf, w, pk, ps, pw, pend
        if not pk:
            return
        k_ = torch.cat([keys] + pk)
        s_ = torch.cat([sdf] + ps)
        w_ = torch.cat([w] + pw)
        keys, inv = torch.unique(k_, return_inverse=True)
        sdf = torch.zeros(len(keys), device=device).index_add_(0, inv, s_)
        w = torch.zeros(len(keys), device=device).index_add_(0, inv, w_)
        pk, ps, pw, pend = [], [], [], 0

    for s in range(0, len(xyz), batch):
        p = torch.as_tensor(xyz[s:s + batch], dtype=torch.float32, device=device)
        o = torch.as_tensor(origin[s:s + batch], dtype=torch.float32, device=device)
        ray = p - o
        dist = ray.norm(dim=1, keepdim=True).clamp_min(1e-6)
        dirn = ray / dist
        smp = p.unsqueeze(1) + dirn.unsqueeze(1) * steps.view(1, -1, 1)          # B,K,3
        ok = (steps.view(1, -1) > -dist + voxel)                                 # stay in front of sensor
        val = (-steps).view(1, -1).expand(len(p), -1).clamp(-trunc, trunc) / trunc
        # samples behind the surface count less (they may be inside thin objects)
        wt = torch.where(steps.view(1, -1) > 0, 1.0 - steps.view(1, -1) / (trunc + voxel), 1.0).expand(len(p), -1)
        pk.append(hash_keys(torch.floor(smp[ok] / voxel).to(torch.int64)))
        ps.append((val * wt)[ok])
        pw.append(wt[ok])
        pend += len(pk[-1])
        if pend > merge_every:                       # merge rarely: each merge sorts everything
            merge()
    merge()
    return keys, sdf / w.clamp_min(1e-6), w


def extract_mesh(keys, tsdf, w, voxel, min_weight, block=192):
    from skimage.measure import marching_cubes
    good = w >= min_weight
    k = _unhash(keys[good]).cpu().numpy()
    v = tsdf[good].cpu().numpy()
    lo = k.min(0)
    k -= lo
    bid = k // block
    ub, inv = np.unique(bid, axis=0, return_inverse=True)
    def one(b):
        o = b * block
        # include a 1-voxel apron from neighbours so blocks join seamlessly
        sel = np.all((k >= o - 1) & (k <= o + block), axis=1)
        kk = k[sel] - (o - 1)
        vol = np.full((block + 2,) * 3, 1.0, np.float32)
        mask = np.zeros_like(vol, bool)
        vol[kk[:, 0], kk[:, 1], kk[:, 2]] = v[sel]
        mask[kk[:, 0], kk[:, 1], kk[:, 2]] = True
        if mask.sum() < 8 or vol[mask].min() > 0 or vol[mask].max() < 0:
            return None
        try:
            vv, ff, _, _ = marching_cubes(vol, 0.0, mask=mask)
        except (ValueError, RuntimeError):
            return None
        return (vv + (o - 1) + lo + 0.5) * voxel, ff

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(min(16, os.cpu_count() or 4)) as ex:
        parts = [r for r in ex.map(one, ub) if r is not None]
    verts, faces, nv = [], [], 0
    for vv, ff in parts:
        verts.append(vv)
        faces.append(ff + nv)
        nv += len(vv)
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.concatenate(verts), np.concatenate(faces)


def write_ply(path, V, F, C=None):
    with open(path, "wb") as f:
        hdr = ["ply", "format binary_little_endian 1.0", f"element vertex {len(V)}",
               "property float x", "property float y", "property float z"]
        if C is not None:
            hdr += ["property uchar red", "property uchar green", "property uchar blue"]
        hdr += [f"element face {len(F)}", "property list uchar int vertex_indices", "end_header"]
        f.write(("\n".join(hdr) + "\n").encode())
        vt = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")] + ([("r", "u1"), ("g", "u1"), ("b", "u1")] if C is not None else [])
        va = np.empty(len(V), vt)
        va["x"], va["y"], va["z"] = V[:, 0], V[:, 1], V[:, 2]
        if C is not None:
            va["r"], va["g"], va["b"] = C[:, 0], C[:, 1], C[:, 2]
        f.write(va.tobytes())
        fa = np.empty(len(F), [("n", "u1"), ("i", "<i4", (3,))])
        fa["n"] = 3
        fa["i"] = F
        f.write(fa.tobytes())


def run(ctx):
    cfg = ctx.cfg["mesh"]
    d = ctx.stage_dir(NAME)
    src, src_stage = ctx.latest_cloud("export")
    cloud = load_cloud(src)
    origins = np.load(os.path.join(ctx.stage_dir("mapbuild", create=False), "frame_origin.npy"))
    sel = np.flatnonzero(cloud["frame"] % cfg["every"] == 0)
    if "cls" in cloud:
        sel = sel[cloud["cls"][sel] != 7]
    shift = np.floor(cloud["xyz"].min(0))
    xyz = cloud["xyz"][sel] - shift
    org = origins[cloud["frame"][sel]] - shift
    dev = ctx.device
    log(f"TSDF fusion of {len(xyz):,} rays, voxel {cfg['voxel']} m on {dev}")
    keys, tsdf, w = tsdf_fuse(xyz, org, cfg["voxel"], cfg["sdf_trunc"], dev)
    log(f"{len(keys):,} voxels")
    V, F = extract_mesh(keys, tsdf, w, cfg["voxel"], cfg["min_weight"])
    V = V + shift
    C = None
    if cfg["color"] and "rgb" in cloud:
        from scipy.spatial import cKDTree
        _, j = cKDTree(cloud["xyz"][::4]).query(V, workers=-1)
        C = cloud["rgb"][::4][j]
    from .export import output_dir
    out = os.path.join(output_dir(ctx), "mesh.ply")
    write_ply(out, V, F, C)
    log(f"mesh: {len(V):,} vertices, {len(F):,} triangles -> {out}")
    write_json(os.path.join(d, "report.json"), {"input": src_stage, "vertices": int(len(V)),
                                                "triangles": int(len(F)), "file": out})

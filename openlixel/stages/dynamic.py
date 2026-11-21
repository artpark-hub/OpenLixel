"""Stage 7 - DYNAMICREMOVE: remove moving objects (people, vehicles) with DUFOMap.

DUFOMap (Duberg et al., RA-L 2024) ray-casts every scan into an UFOMap octree; space that
was observed empty at any time is "void", and points that fall in void are dynamic.
Every scan is inserted with its lidar origin, then the whole map is segmented.
"""
import os

import numpy as np

from ..util import load_cloud, log, save_cloud, write_json

NAME = "dynamic"


def run(ctx):
    from dufomap import dufomap
    cfg = ctx.cfg["dynamic"]
    d = ctx.stage_dir(NAME)
    src, src_stage = ctx.latest_cloud(NAME)
    cloud = load_cloud(src)
    origins = np.load(os.path.join(ctx.stage_dir("mapbuild", create=False), "frame_origin.npy"))
    xyz, frames = cloud["xyz"], cloud["frame"]
    order = np.argsort(frames, kind="stable")
    bounds = np.flatnonzero(np.diff(frames[order])) + 1
    groups = np.split(order, bounds)
    # DUFOMap works in float32: shift to a local origin to keep millimetre precision
    shift = np.floor(xyz.min(0))
    dm = dufomap(cfg["resolution"], cfg["d_s"], cfg["d_p"], num_threads=cfg["threads"],
                 hit_extension=True, ray_passthrough_hits=False)
    used = 0
    for gi, g in enumerate(groups[::cfg["every"]]):
        f = frames[g[0]]
        o = origins[f]
        p = xyz[g]
        p = p[np.linalg.norm(p - o, axis=1) < cfg["max_range"]]
        if len(p) < 10:
            continue
        pose = np.eye(4)
        pose[:3, 3] = o - shift
        dm.run(p - shift, pose, cloud_transform=False)
        used += 1
        if gi % 500 == 0:
            log(f"  integrated {gi}/{len(groups[::cfg['every']])} scans")
    dm.oncePropagateCluster(if_propagate=True, if_cluster=False)
    labels = dm.segment(xyz - shift, np.eye(4), cloud_transform=False).astype(bool)
    log(f"dynamic points: {labels.sum():,} of {len(labels):,} ({labels.mean() * 100:.2f}%)")
    save_cloud({k: v[~labels] for k, v in cloud.items()}, os.path.join(d, "cloud"))
    save_cloud({k: v[labels] for k, v in cloud.items()}, os.path.join(d, "removed"))
    write_json(os.path.join(d, "report.json"), {"input": src_stage, "scans": used,
                                                "dynamic_points": int(labels.sum()),
                                                "points_out": int((~labels).sum())})

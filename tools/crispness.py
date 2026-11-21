#!/usr/bin/env python3
"""Trajectory quality without ground truth: build the map from the SAME raw lidar points
with different trajectories and measure how thin planar surfaces come out (a better
trajectory gives crisper walls/floors). Lower thickness = better.

    python tools/crispness.py WORKDIR name1=traj1 [name2=traj2 ...] [--every 3] [--cell 0.25]

Trajectory files may be openlixel/TUM, K1 poses.csv or Lixel Studio poses.csv.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_traj import load  # noqa: E402
from openlixel.stages.ingest import Scan  # noqa: E402
from openlixel.stages.mapbuild import deskew  # noqa: E402


def thickness(xyz, cell, min_pts=40, planar=0.15):
    """Per-cell PCA; for planar cells return sqrt(smallest eigenvalue) (plane thickness)."""
    import torch
    X = torch.as_tensor(xyz - xyz.mean(0), dtype=torch.float64)
    k = torch.floor(X / cell).long()
    off = 1 << 20
    h = ((k[:, 0] + off) << 42) | ((k[:, 1] + off) << 21) | (k[:, 2] + off)
    u, inv, cnt = torch.unique(h, return_inverse=True, return_counts=True)
    M = len(u)
    mu = torch.zeros((M, 3), dtype=X.dtype).index_add_(0, inv, X) / cnt.unsqueeze(1)
    D = X - mu[inv]
    C = torch.zeros((M, 3, 3), dtype=X.dtype).index_add_(0, inv, D.unsqueeze(2) * D.unsqueeze(1))
    C /= cnt.view(-1, 1, 1)
    ok = cnt >= min_pts
    ev = torch.zeros((M, 3), dtype=X.dtype)
    idx = torch.nonzero(ok).squeeze(1)
    for s in range(0, len(idx), 200_000):
        ev[idx[s:s + 200_000]] = torch.linalg.eigvalsh(C[idx[s:s + 200_000]])
    l0, l1, l2 = ev[:, 0], ev[:, 1], ev[:, 2]
    plan = ok & (l0 < planar * l1) & (l1 > 0.05 * l2)          # flat, not a line
    return torch.sqrt(l0[plan].clamp_min(0)).numpy(), cnt[plan].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("trajs", nargs="+")
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--cell", type=float, default=0.25)
    ap.add_argument("--max-range", type=float, default=30.0)
    a = ap.parse_args()
    import torch
    scan = Scan(os.path.join(a.work, "01_ingest")) if os.path.isdir(os.path.join(a.work, "01_ingest", "lidar")) else None
    print(f"{'map':16s} {'planar cells':>12s} {'median thick':>13s} {'mean thick':>11s} {'p90':>8s}")
    # name=PATH: a trajectory file (map built from raw points) or a cloud folder (scored as is)
    is_cloud = lambda v: os.path.isdir(v) or v.lower().endswith((".las", ".laz"))
    clouds = {k: v for k, v in (kv.split("=", 1) for kv in a.trajs) if is_cloud(v)}
    trajs = {k: load(v) for k, v in (kv.split("=", 1) for kv in a.trajs) if not is_cloud(v)}
    for name, folder in clouds.items():
        if os.path.isdir(folder):
            xyz = np.load(os.path.join(folder, "xyz.npy"), mmap_mode="r")
        else:
            from openlixel.util import read_las
            xyz = read_las(folder)["xyz"]
        sub = np.asarray(xyz[::a.every])
        th, n = thickness(sub, a.cell)
        print(f"{name:16s} {len(th):12d} {np.median(th) * 1000:10.2f} mm {np.average(th, weights=n) * 1000:8.2f} mm "
              f"{np.percentile(th, 90) * 1000:6.2f} mm   (cloud, every {a.every}th point)")
    if not trajs:
        return
    t0 = max(t.t[0] for t in trajs.values())
    t1 = min(t.t[-1] for t in trajs.values())
    print(f"common time span {t1 - t0:.0f} s, every {a.every}th frame, cell {a.cell} m")
    print(f"{'map':16s} {'planar cells':>12s} {'median thick':>13s} {'mean thick':>11s} {'p90':>8s}")
    res = {}
    for name, tr in trajs.items():
        c = deskew(scan, tr, torch.device("cpu"), 0.5, a.max_range, a.every)
        k = (c["time"] >= t0) & (c["time"] <= t1)
        th, n = thickness(c["xyz"][k], a.cell)
        res[name] = th
        print(f"{name:16s} {len(th):12d} {np.median(th) * 1000:10.2f} mm {np.average(th, weights=n) * 1000:8.2f} mm "
              f"{np.percentile(th, 90) * 1000:6.2f} mm")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Head-to-head evaluation of an openlixel run against Lixel Studio's processed output
(and the K1's on-board map), all brought into the on-board frame through trajectories.

    python tools/vs_reference.py WORK --studio-las S.las --studio-poses S_poses.csv
                                 [--onboard-las map.las] [--cad cad.ply] [--floor-z -0.19]

Metrics
  trajectory   ATE of ours and Studio's vs each other
  agreement    nearest-neighbour distances between maps, both directions (accuracy/completeness)
  sharpness    count-weighted plane thickness over 0.25 m cells (lower = crisper)
  floor        per 1 m tile, std of floor points about a fitted plane (a flat floor: lower = less noise)
  CAD          each map cropped around the robot, ICP-aligned to the CAD surface,
               point-to-surface distance (lower = more faithful shape)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_traj import load  # noqa: E402
from crispness import thickness  # noqa: E402
from openlixel.stages.slam import umeyama  # noqa: E402
from openlixel.util import load_cloud, nn_report, read_las  # noqa: E402


def align(src_traj, dst_traj):
    """Rigid transform taking src-trajectory frame -> dst-trajectory frame (positions over common time)."""
    t0, t1 = max(src_traj.t[0], dst_traj.t[0]), min(src_traj.t[-1], dst_traj.t[-1])
    t = dst_traj.t[(dst_traj.t >= t0) & (dst_traj.t <= t1)]
    R, tt = umeyama(src_traj.at(t)[1], dst_traj.at(t)[1])
    err = np.linalg.norm(src_traj.at(t)[1] @ R.T + tt - dst_traj.at(t)[1], axis=1)
    return R, tt, err


def floor_noise(xyz, floor_z, tile=1.0, band=0.06, min_pts=400):
    m = np.abs(xyz[:, 2] - floor_z) < band
    f = xyz[m]
    ij = np.floor(f[:, :2] / tile).astype(np.int64)
    key = ij[:, 0] * 100003 + ij[:, 1]
    o = np.argsort(key)
    key, f = key[o], f[o]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    stds = []
    for b, e in zip(starts, np.r_[starts[1:], len(key)]):
        p = f[b:e]
        if len(p) < min_pts:
            continue
        A = np.c_[p[:, 0], p[:, 1], np.ones(len(p))]
        coef, *_ = np.linalg.lstsq(A, p[:, 2], rcond=None)
        r = p[:, 2] - A @ coef
        r = r[np.abs(r) < 4 * np.std(r)]
        stds.append(r.std())
    return np.array(stds)


def sample_mesh(path, n=400_000, seed=0):
    import trimesh
    m = trimesh.load(path, force="mesh")
    pts, fi = trimesh.sample.sample_surface(m, n, seed=seed)
    return np.asarray(pts), m


def cad_fit(xyz, cad_pts, margin=0.10, iters=30):
    from scipy.spatial import cKDTree
    lo, hi = cad_pts.min(0) - margin, cad_pts.max(0) + margin
    P = xyz[np.all((xyz >= lo) & (xyz <= hi), axis=1)]
    if len(P) < 1000:
        return None
    tree = cKDTree(cad_pts)
    R, t = np.eye(3), np.zeros(3)
    for _ in range(iters):                       # robust ICP of the scan crop onto the CAD surface
        Q = P @ R.T + t
        d, j = tree.query(Q, workers=-1)
        k = d < max(0.03, np.percentile(d, 70))
        if k.sum() < 100:
            break
        dR, dt = umeyama(Q[k], cad_pts[j[k]])
        R, t = dR @ R, dR @ t + dt
    d, _ = tree.query(P @ R.T + t, workers=-1)
    return {"points": len(P), "median_mm": np.median(d) * 1000, "within_1cm": (d < 0.01).mean(),
            "within_2cm": (d < 0.02).mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--studio-las", required=True)
    ap.add_argument("--studio-poses", required=True)
    ap.add_argument("--onboard-las", default="")
    ap.add_argument("--cad", default="")
    ap.add_argument("--floor-z", type=float, default=None, help="floor height in the on-board frame")
    ap.add_argument("--stage", default="colorize")
    a = ap.parse_args()

    onb_tr = load(os.path.join(a.work, "01_ingest", "project_data", "poses.csv"))
    our_tr = load(os.path.join(a.work, "03_slam", "trajectory.tum"))
    stu_tr = load(a.studio_poses)

    # ---- trajectories (everything expressed in the on-board frame)
    R_o, t_o, e_o = align(our_tr, onb_tr)
    R_s, t_s, e_s = align(stu_tr, onb_tr)
    _, _, e_os = align(our_tr, stu_tr)
    L = float(np.linalg.norm(np.diff(onb_tr.p, axis=0), axis=1).sum())
    print(f"\n== trajectory (path {L:.0f} m)")
    print(f"  openlixel vs Lixel Studio : ATE rmse {np.sqrt((e_os ** 2).mean()) * 1000:6.1f} mm, max {e_os.max() * 1000:.1f} mm")
    print(f"  on-board  vs Lixel Studio : ATE rmse {np.sqrt((e_s ** 2).mean()) * 1000:6.1f} mm, max {e_s.max() * 1000:.1f} mm")

    # ---- load maps
    sd = sorted(d for d in os.listdir(a.work) if d.endswith("_" + a.stage))[-1]
    ours = load_cloud(os.path.join(a.work, sd, "cloud"), fields={"xyz", "colored"})
    maps = {"openlixel": ours["xyz"] @ R_o.T + t_o}
    st = read_las(a.studio_las)
    maps["Lixel Studio"] = st["xyz"] @ R_s.T + t_s
    if a.onboard_las:
        maps["K1 on-board"] = read_las(a.onboard_las)["xyz"]
    print("\n== maps")
    for k, v in maps.items():
        extra = f", {ours['colored'].mean() * 100:.1f}% camera-coloured" if k == "openlixel" and "colored" in ours else ""
        print(f"  {k:13s} {len(v):>12,} points{extra}")

    # ---- agreement / completeness vs Studio
    print("\n== agreement with Lixel Studio's map (nearest-neighbour distance)")
    S = maps["Lixel Studio"]
    for k in [m for m in maps if m != "Lixel Studio"]:
        fw = nn_report(maps[k], S)
        bw = nn_report(S, maps[k])
        print(f"  {k:13s} -> Studio: median {fw['p50'] * 1000:5.1f} mm, {fw['within_5cm'] * 100:5.1f}% < 5 cm"
              f"   | Studio -> {k}: median {bw['p50'] * 1000:5.1f} mm, {bw['within_5cm'] * 100:5.1f}% < 5 cm (completeness)")

    # ---- sharpness
    print("\n== sharpness (plane thickness, 0.25 m cells; lower = crisper)")
    rng = np.random.default_rng(0)
    for k, v in maps.items():
        sub = v[rng.choice(len(v), min(len(v), 15_000_000), replace=False)]
        th, n = thickness(sub, 0.25)
        print(f"  {k:13s} median {np.median(th) * 1000:5.2f} mm   weighted {np.average(th, weights=n) * 1000:5.2f} mm"
              f"   ({len(th)} planar cells)")

    # ---- floor flatness
    fz = a.floor_z
    if fz is None:
        z = maps["Lixel Studio"][:, 2]
        h, e = np.histogram(z, bins=np.arange(np.percentile(z, 0.5), np.percentile(z, 50), 0.01))
        fz = e[np.argmax(h)] + 0.005
    print(f"\n== floor flatness (floor z = {fz:.3f}; std about a plane per 1 m tile; lower = less noise)")
    for k, v in maps.items():
        s = floor_noise(v, fz)
        if len(s):
            print(f"  {k:13s} median {np.median(s) * 1000:5.2f} mm   p90 {np.percentile(s, 90) * 1000:5.2f} mm   ({len(s)} tiles)")

    # ---- CAD fidelity
    if a.cad:
        cad, _ = sample_mesh(a.cad)
        print("\n== fit to the Opentrons CAD model (scan crop ICP-aligned to the CAD surface)")
        for k, v in maps.items():
            r = cad_fit(v, cad)
            if r:
                print(f"  {k:13s} {r['points']:>9,} pts  median {r['median_mm']:5.1f} mm  "
                      f"{r['within_1cm'] * 100:5.1f}% < 1 cm  {r['within_2cm'] * 100:5.1f}% < 2 cm")


if __name__ == "__main__":
    main()

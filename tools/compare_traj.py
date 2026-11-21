#!/usr/bin/env python3
"""Compare trajectories (ours, the K1 on-board poses.csv, Lixel Studio's outputs).

    python tools/compare_traj.py REF EST [EST ...] [--names a,b,...]

Formats are detected from the header/delimiter:
  * TUM / openlixel trajectory.txt     t x y z qx qy qz qw        (space)
  * K1 on-board project_data/poses.csv t,x,y,z,qx,qy,qz,qw        (comma)
  * Lixel Studio Optimize/poses.csv, lio.xyz, high_frequency_poses.csv
                                       t x y z qw qx qy qz        (space, header says qw first)
Each estimate is rigidly aligned to the reference (Umeyama on positions, no scale), then:
  ATE  = absolute position error after alignment
  RPE  = relative translation error over 10 m of travel (drift), and rotation drift per 10 m
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openlixel.stages.slam import umeyama  # noqa: E402
from openlixel.util import Trajectory  # noqa: E402


def load(path):
    head = open(path).readline()
    comma = "," in head and not head.startswith("#")
    a = np.loadtxt(path, delimiter="," if comma else None, comments="#", ndmin=2)
    if not comma and "qw qx" in head.replace(",", " ").lower():
        q = a[:, [5, 6, 7, 4]]                       # w first -> xyzw
    else:
        q = a[:, 4:8]
    return Trajectory(a[:, 0], a[:, 1:4], q)


def rpe(est, ref, seg=10.0):
    """Relative error over segments of `seg` metres of travel along the reference."""
    t = ref.t
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ref.p, axis=0), axis=1))]
    Te = est.matrices_at(t)
    Tr = ref.matrices()
    errs_t, errs_r = [], []
    j = 0
    for i in range(len(t)):
        while j < len(t) and d[j] - d[i] < seg:
            j += 1
        if j >= len(t):
            break
        dr = np.linalg.inv(Tr[i]) @ Tr[j]
        de = np.linalg.inv(Te[i]) @ Te[j]
        E = np.linalg.inv(dr) @ de
        errs_t.append(np.linalg.norm(E[:3, 3]))
        errs_r.append(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1))))
    if not errs_t:
        return None, None
    return np.array(errs_t), np.array(errs_r)


def _matrices_at(self, t):
    R, p = self.at(t)
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3] = R
    T[:, :3, 3] = p
    return T


Trajectory.matrices_at = _matrices_at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("est", nargs="+")
    ap.add_argument("--names", default="")
    ap.add_argument("--seg", type=float, default=10.0)
    a = ap.parse_args()
    ref = load(a.ref)
    names = a.names.split(",") if a.names else [os.path.basename(e) for e in a.est]
    length = float(np.linalg.norm(np.diff(ref.p, axis=0), axis=1).sum())
    print(f"reference {a.ref}: {len(ref)} poses, {ref.t[-1] - ref.t[0]:.0f} s, path {length:.1f} m, "
          f"start-end gap {np.linalg.norm(ref.p[-1] - ref.p[0]):.2f} m")
    print(f"{'estimate':28s} {'ATE rmse':>9s} {'ATE max':>8s} {'drift/' + str(int(a.seg)) + 'm':>10s} "
          f"{'p95':>7s} {'rot/' + str(int(a.seg)) + 'm':>9s} {'end gap':>8s}")
    for name, path in zip(names, a.est):
        est = load(path)
        t0, t1 = max(est.t[0], ref.t[0]), min(est.t[-1], ref.t[-1])
        sel = (ref.t >= t0) & (ref.t <= t1)
        r = Trajectory(ref.t[sel], ref.p[sel], ref.q[sel])
        pe = est.at(r.t)[1]
        R, t = umeyama(pe, r.p)
        err = np.linalg.norm(pe @ R.T + t - r.p, axis=1)
        et, er = rpe(est, r, a.seg)
        drift = f"{np.mean(et) * 100:8.1f}cm" if et is not None else "   n/a"
        p95 = f"{np.percentile(et, 95) * 100:5.1f}cm" if et is not None else "  n/a"
        rot = f"{np.mean(er):7.3f}°" if er is not None else "   n/a"
        print(f"{name:28s} {np.sqrt((err ** 2).mean()) * 100:7.1f}cm {err.max() * 100:6.1f}cm {drift:>10s} "
              f"{p95:>7s} {rot:>9s} {np.linalg.norm(pe[-1] - pe[0]):7.2f}m")


if __name__ == "__main__":
    main()

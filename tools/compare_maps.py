#!/usr/bin/env python3
"""Compare an openlixel map with a reference map (e.g. the K1's on-board map.las).

    python tools/compare_maps.py WORKDIR REF.las [--stage filter] [--onboard-poses poses.csv]

Our map lives in GLIM's world frame; it is aligned to the reference frame with the rigid
transform between our trajectory and the scanner's on-board trajectory (no ICP, so the
numbers measure real agreement), then nearest-neighbour distances are reported both ways.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openlixel.stages.slam import umeyama  # noqa: E402
from openlixel.util import Trajectory, load_cloud, nn_report, read_las  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("work")
ap.add_argument("ref")
ap.add_argument("--stage", default="")
ap.add_argument("--onboard-poses", default="")
ap.add_argument("--ref-poses", default="", help="trajectory in the reference map's frame (e.g. Lixel Studio "
                "high_frequency_poses.csv); default: the K1 on-board poses.csv")
a = ap.parse_args()

stages = [a.stage] if a.stage else ["colorize", "denoise", "filter", "dynamic", "mapbuild"]
for s in stages:
    cands = [d for d in os.listdir(a.work) if d.endswith("_" + s)]
    if cands and os.path.isdir(os.path.join(a.work, cands[0], "cloud")):
        src = os.path.join(a.work, cands[0], "cloud")
        break
else:
    sys.exit("no cloud found")
cloud = load_cloud(src, mmap=True, fields={"xyz"})
xyz = np.asarray(cloud["xyz"])
print(f"ours: {src}  {len(xyz):,} points")

est = Trajectory.load_tum(os.path.join(a.work, "03_slam", "trajectory.tum"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_traj import load  # noqa: E402
pp = a.ref_poses or a.onboard_poses or os.path.join(a.work, "01_ingest", "project_data", "poses.csv")
ref_tr = load(pp)
t = ref_tr.t[(ref_tr.t >= est.t[0]) & (ref_tr.t <= est.t[-1])]
R, tr = umeyama(est.at(t)[1], ref_tr.at(t)[1])
xyz = xyz @ R.T + tr

ref = read_las(a.ref)["xyz"]
print(f"reference: {a.ref}  {len(ref):,} points")
fw = nn_report(xyz, ref)
bw = nn_report(ref, xyz)
fmt = lambda r: (f"p50 {r['p50'] * 1000:.1f} mm  p90 {r['p90'] * 1000:.1f} mm  p99 {r['p99'] * 1000:.1f} mm  "
                 f"<5cm {r['within_5cm'] * 100:.1f}%  <10cm {r['within_10cm'] * 100:.1f}%")
print("ours -> ref :", fmt(fw))
print("ref  -> ours:", fmt(bw))

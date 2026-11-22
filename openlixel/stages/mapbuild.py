"""Map assembly: every lidar point placed with the trajectory interpolated at its own
timestamp (motion de-skew), on the GPU. Output: columnar cloud in <stage>/cloud."""
import os

import numpy as np

from ..util import Trajectory, log, nn_report, save_cloud, write_json

NAME = "mapbuild"


def trajectory_for(ctx, which=None):
    which = which or ctx.cfg["mapbuild"]["trajectory"]
    if which == "onboard":
        p = ctx.scan().onboard_poses()
        if not p:
            raise RuntimeError("no on-board poses in this scan")
        return Trajectory.load_csv(p)
    base = os.path.join(ctx.stage_dir("slam", create=False), "trajectory.tum")
    if which == "imu":                     # IMU-rate (~200 Hz) refinement of the optimised trajectory
        p = os.path.join(ctx.stage_dir("slam", create=False), "trajectory_imu.tum")
        if not os.path.exists(p) or os.path.getmtime(p) < os.path.getmtime(base):
            from ..imu_densify import densify
            densify(Trajectory.load_tum(base), ctx.scan().imu()).save_tum(p)
        return Trajectory.load_tum(p)
    return Trajectory.load_tum(base)


def deskew(scan, traj, device, min_range=0.5, max_range=120.0, every=1, batch=8_000_000):
    """-> dict(xyz world float64, intensity, time, frame) for all kept points."""
    import torch
    fidx = np.arange(0, scan.n_frames, every)
    sel = np.zeros(len(scan.arr("toff_us")), bool)
    for i in fidx:
        sel[scan.frame_start[i]:scan.frame_start[i] + scan.frame_count[i]] = True
    xyz_all = scan.arr("xyz")
    t_all = scan.point_times()
    frame_all = np.repeat(np.arange(scan.n_frames, dtype=np.int32), scan.frame_count)
    r = np.linalg.norm(np.asarray(xyz_all), axis=1)
    sel &= (r > min_range) & (r < max_range) & (t_all >= traj.t[0]) & (t_all <= traj.t[-1])
    idx = np.flatnonzero(sel)
    out = np.empty((len(idx), 3), np.float64)
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        out[s:s + len(b)] = traj.transform_points_torch(np.asarray(xyz_all[b]), t_all[b], device).cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return {"xyz": out, "intensity": np.asarray(scan.arr("intensity"))[idx],
            "time": t_all[idx], "frame": frame_all[idx]}


def run(ctx):
    cfg = ctx.cfg["mapbuild"]
    d = ctx.stage_dir(NAME)
    scan = ctx.scan()
    traj = trajectory_for(ctx)
    dev = ctx.device
    log(f"de-skewing {len(scan.arr('toff_us')):,} points on {dev}")
    cloud = deskew(scan, traj, dev, cfg["min_range"], cfg["max_range"], cfg["every"])
    if cfg.get("voxel", 0) > 0:
        from .filter import voxel_first
        k = voxel_first(cloud["xyz"], cfg["voxel"], dev)
        cloud = {kk: v[k] for kk, v in cloud.items()}
    # lidar ray origin + body orientation per frame (ray casting, ground segmentation)
    R, p = traj.at(scan.frame_ts + 0.05)                     # mid-sweep
    t_il = scan.cal.T_imu_lidar[:3, 3]
    np.save(os.path.join(d, "frame_origin.npy"), p + R @ t_il)
    np.save(os.path.join(d, "frame_rot.npy"), R)
    save_cloud(cloud, os.path.join(d, "cloud"))
    rep = {"points": int(len(cloud["xyz"])), "bbox_min": cloud["xyz"].min(0), "bbox_max": cloud["xyz"].max(0)}
    log(f"map: {rep['points']:,} points, bbox {np.round(rep['bbox_min'], 1)} .. {np.round(rep['bbox_max'], 1)}")
    write_json(os.path.join(d, "report.json"), rep)

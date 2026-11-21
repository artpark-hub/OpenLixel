"""Stages 3-5 - LIO + GLOBALOPTIMIZE with GLIM (Koide et al., GPU-accelerated).

GLIM does tightly-coupled LiDAR-IMU odometry (GPU VGICP + iSAM2 IMU preintegration),
sub-mapping and global mapping with implicit loop closure and global optimisation.
We feed it a ROS2 bag made from the ingested scan (points already in the IMU frame, so
T_lidar_imu = identity) and read back the globally optimised IMU trajectory.
"""
import glob
import json
import os
import re
import shutil

import numpy as np

from ..util import Trajectory, log, write_json

NAME = "slam"


# ------------------------------------------------------------- ROS2 bag ----
def write_bag(scan, bag_dir, min_range=0.3, max_range=200.0):
    from rosbags.rosbag2 import StoragePlugin, Writer
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS2_JAZZY)
    Imu = ts.types["sensor_msgs/msg/Imu"]
    PC2 = ts.types["sensor_msgs/msg/PointCloud2"]
    PF = ts.types["sensor_msgs/msg/PointField"]
    Header = ts.types["std_msgs/msg/Header"]
    Time = ts.types["builtin_interfaces/msg/Time"]
    Vec3 = ts.types["geometry_msgs/msg/Vector3"]
    Quat = ts.types["geometry_msgs/msg/Quaternion"]

    def stamp(t):
        s = int(np.floor(t))
        return Time(sec=s, nanosec=int(round((t - s) * 1e9)) % 1_000_000_000)

    fields = [PF(name=n, offset=4 * i, datatype=7, count=1) for i, n in enumerate(["x", "y", "z", "intensity", "t"])]
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"), ("t", "<f4")])
    cov0 = np.zeros(9)
    covn = np.zeros(9); covn[0] = -1.0

    imu = scan.imu()
    events = [(t, 0, i) for i, t in enumerate(imu[:, 0])]
    # a lidar frame is "received" once its last point has been measured
    for i in range(scan.n_frames):
        events.append((scan.frame_ts[i] + 0.1, 1, i))
    events.sort()

    if os.path.exists(bag_dir):
        shutil.rmtree(bag_dir)
    n_pts = 0
    with Writer(bag_dir, version=8, storage_plugin=StoragePlugin.SQLITE3) as w:
        ci = w.add_connection("/imu", Imu.__msgtype__, typestore=ts)
        cp = w.add_connection("/points", PC2.__msgtype__, typestore=ts)
        for t_rx, kind, i in events:
            if kind == 0:
                t, g, a = imu[i, 0], imu[i, 1:4], imu[i, 4:7]
                msg = Imu(header=Header(stamp=stamp(t), frame_id="imu"),
                          orientation=Quat(x=0.0, y=0.0, z=0.0, w=1.0), orientation_covariance=covn,
                          angular_velocity=Vec3(x=g[0], y=g[1], z=g[2]), angular_velocity_covariance=cov0,
                          linear_acceleration=Vec3(x=a[0], y=a[1], z=a[2]), linear_acceleration_covariance=cov0)
            else:
                f = scan.frame(i)
                r = np.linalg.norm(f["xyz"], axis=1)
                k = (r > min_range) & (r < max_range) & np.isfinite(r)
                arr = np.empty(int(k.sum()), dt)
                arr["x"], arr["y"], arr["z"] = f["xyz"][k, 0], f["xyz"][k, 1], f["xyz"][k, 2]
                arr["intensity"] = f["intensity"][k]
                arr["t"] = (f["time"][k] - scan.frame_ts[i]).astype(np.float32)
                n_pts += len(arr)
                msg = PC2(header=Header(stamp=stamp(scan.frame_ts[i]), frame_id="imu"),
                          height=1, width=len(arr), fields=fields, is_bigendian=False,
                          point_step=dt.itemsize, row_step=dt.itemsize * len(arr),
                          data=np.frombuffer(arr.tobytes(), np.uint8), is_dense=True)
            w.write(ci if kind == 0 else cp, int(round(t_rx * 1e9)), ts.serialize_cdr(msg, msg.__msgtype__))
    log(f"bag: {len(imu)} imu + {scan.n_frames} clouds ({n_pts:,} points)")


# --------------------------------------------------------- GLIM config ----
def _load_jsonc(path):
    s = open(path).read()
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    s = re.sub(r"(?m)^\s*//.*$", "", s)
    s = re.sub(r",\s*//[^\n]*", ",", s)
    s = re.sub(r"(?<=[\d\"\]e])\s*//[^\n]*", "", s)
    return json.loads(s)


def make_glim_config(src_dir, dst_dir, cfg):
    os.makedirs(dst_dir, exist_ok=True)
    gpu = cfg["gpu"]
    files = {}
    for p in glob.glob(os.path.join(src_dir, "config*.json")):
        files[os.path.basename(p)] = _load_jsonc(p)

    g = files["config.json"]["global"]
    g["config_odometry"] = "config_odometry_gpu.json" if gpu else "config_odometry_cpu.json"
    g["config_sub_mapping"] = "config_sub_mapping_gpu.json" if gpu else "config_sub_mapping_cpu.json"
    g["config_global_mapping"] = "config_global_mapping_gpu.json" if gpu else "config_global_mapping_cpu.json"

    ros = files["config_ros.json"]["glim_ros"]
    ros.update({"imu_topic": "/imu", "points_topic": "/points", "acc_scale": 1.0,
                "extension_modules": [], "playback_speed": 0.0,
                "imu_frame_id": "imu", "lidar_frame_id": "imu", "base_frame_id": "imu"})

    sen = files["config_sensors.json"]["sensors"]
    sen.update({"T_lidar_imu": [0, 0, 0, 0, 0, 0, 1], "intensity_field": "intensity",
                "imu_acc_noise": cfg["imu_acc_noise"], "imu_gyro_noise": cfg["imu_gyro_noise"],
                "autoconf_perpoint_times": False, "perpoint_relative_time": True,
                "perpoint_time_scale": 1.0, "global_shutter_lidar": False})

    pre = files["config_preprocess.json"]["preprocess"]
    pre.update({"distance_near_thresh": cfg["min_range"], "distance_far_thresh": cfg["max_range"],
                "downsample_resolution": cfg["downsample"],
                "random_downsample_target": cfg["random_downsample_target"],
                "num_threads": cfg["threads"]})

    for name in ("config_odometry_gpu.json", "config_odometry_cpu.json"):
        if name in files:
            od = files[name]["odometry_estimation"]
            od["num_threads"] = cfg["threads"]
            if "voxel_resolution" in od:
                od["voxel_resolution"] = cfg["voxel_resolution"]
    for name in ("config_global_mapping_gpu.json", "config_global_mapping_cpu.json"):
        if name in files:
            gm = files[name]["global_mapping"]
            gm["max_implicit_loop_distance"] = cfg["loop_max_distance"]
            gm["min_implicit_loop_overlap"] = cfg["loop_min_overlap"]
    for name, d in files.items():
        with open(os.path.join(dst_dir, name), "w") as f:
            json.dump(d, f, indent=2)


def run_glim(ctx, sdir, cfg):
    from .. import containers
    cont = containers.find_image("glim", cfg.get("container", ""))
    src_cfg = os.path.join(cont, "root/ros2_ws/src/glim/config") if os.path.isdir(cont) else None
    if not src_cfg or not os.path.isdir(src_cfg):
        src_cfg = os.path.join(ctx.project_root, "configs", "glim_defaults")
    make_glim_config(src_cfg, os.path.join(sdir, "glim_config"), cfg)
    os.makedirs(os.path.join(sdir, "home"), exist_ok=True)
    dump = os.path.join(sdir, "dump")
    if os.path.exists(dump):
        shutil.rmtree(dump)
    inner = ("source /opt/ros/jazzy/setup.bash && source /root/ros2_ws/install/setup.bash && "
             "exec ros2 run glim_ros glim_rosbag /slam/bag --ros-args "
             "-p config_path:=/slam/glim_config -p auto_quit:=true -p dump_path:=/slam/dump")
    log("running GLIM (" + ("GPU" if cfg["gpu"] else "CPU") + ")")
    logf = os.path.join(sdir, "glim.log")
    if os.path.exists(logf):
        os.remove(logf)
    containers.run(cont, inner, {sdir: "/slam"}, logf, gpu=cfg["gpu"], home=os.path.join(sdir, "home"),
                   env={"ROS_LOG_DIR": "/slam/home/roslog",
                        "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST", "ROS_DOMAIN_ID": "77",
                        "RCUTILS_COLORIZED_OUTPUT": "0"})
    tail = open(logf, errors="replace").read()[-3000:]
    if not os.path.exists(os.path.join(dump, "traj_imu.txt")):
        raise RuntimeError(f"GLIM produced no trajectory. Log tail:\n{tail}")
    for line in tail.splitlines()[-8:]:
        log("  glim| " + line[-160:])
    return dump


# ------------------------------------------------------------ evaluation ----
def umeyama(A, B):
    """Rigid transform (R, t) minimising |R A + t - B|."""
    ma, mb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((B - mb).T @ (A - ma))
    S = np.eye(3)
    S[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ S @ Vt
    return R, mb - R @ ma


def compare_trajectories(est, ref):
    t0, t1 = max(est.t[0], ref.t[0]), min(est.t[-1], ref.t[-1])
    t = ref.t[(ref.t >= t0) & (ref.t <= t1)]
    _, pe = est.at(t)
    _, pr = ref.at(t)
    R, tr = umeyama(pe, pr)
    err = np.linalg.norm(pe @ R.T + tr - pr, axis=1)
    length = float(np.linalg.norm(np.diff(pr, axis=0), axis=1).sum())
    return {"ate_rmse_m": float(np.sqrt((err ** 2).mean())), "ate_median_m": float(np.median(err)),
            "ate_max_m": float(err.max()), "trajectory_length_m": length,
            "end_point_gap_est_m": float(np.linalg.norm(pe[-1] - pe[0])),
            "end_point_gap_ref_m": float(np.linalg.norm(pr[-1] - pr[0]))}


def run(ctx):
    cfg = ctx.cfg["slam"]
    sdir = ctx.stage_dir(NAME)
    scan = ctx.scan()
    onboard = scan.onboard_poses()
    out_traj = os.path.join(sdir, "trajectory.tum")

    if cfg["engine"] == "onboard":
        if not onboard:
            raise RuntimeError("scan has no on-board poses.csv")
        Trajectory.load_csv(onboard).save_tum(out_traj)
        log("using the scanner's on-board trajectory")
        return

    if cfg["gpu"]:
        import torch
        if not torch.cuda.is_available():
            log("no GPU visible -> GLIM CPU modules")
            cfg = dict(cfg, gpu=False)
    write_bag(scan, os.path.join(sdir, "bag"), min_range=0.3, max_range=cfg["max_range"] + 20)
    dump = run_glim(ctx, sdir, cfg)
    traj = Trajectory.load_tum(os.path.join(dump, "traj_imu.txt"))
    ba_stats = None
    if cfg.get("ba", True):
        # joint lidar bundle adjustment on top of GLIM (plane adjustment over all frames)
        from ..lidar_ba import bundle_adjust
        traj.save_tum(os.path.join(sdir, "trajectory_glim.tum"))
        traj, ba_stats = bundle_adjust(scan, traj, ctx.device, **cfg.get("ba_params", {}))
    traj.save_tum(out_traj)
    shutil.copy(os.path.join(dump, "odom_imu.txt"), os.path.join(sdir, "odometry.tum"))
    rep = {"frames": len(traj), "submaps": len(glob.glob(os.path.join(dump, "0*"))), "bundle_adjustment": ba_stats}
    if onboard:
        rep["vs_onboard"] = compare_trajectories(traj, Trajectory.load_csv(onboard))
        rep["odometry_vs_onboard"] = compare_trajectories(Trajectory.load_tum(os.path.join(sdir, "odometry.tum")),
                                                          Trajectory.load_csv(onboard))
        if ba_stats is not None:
            rep["glim_vs_onboard"] = compare_trajectories(Trajectory.load_tum(os.path.join(sdir, "trajectory_glim.tum")),
                                                          Trajectory.load_csv(onboard))
        log(f"trajectory vs on-board: ATE rmse {rep['vs_onboard']['ate_rmse_m']:.3f} m "
            f"over {rep['vs_onboard']['trajectory_length_m']:.0f} m")
    write_json(os.path.join(sdir, "report.json"), rep)
    if not cfg.get("keep_bag"):
        shutil.rmtree(os.path.join(sdir, "bag"), ignore_errors=True)

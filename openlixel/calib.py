"""Sensor calibration parsed from the config files stored inside the .xbin.

Conventions (verified numerically against the vendor unpacker's sensor_parameter.yaml):
    extrinsic_imu_lidar.yaml   transform (row-major)  = T_imu_lidar   (lidar point -> IMU frame)
    extrinsic_camera_lidar.yaml transform (row-major) = T_cam0_lidar  (lidar point -> camera 0)
    camera.yaml camera_1.camera_pose (row-major)      = T_cam0_cam1
    => T_imu_cam0 = T_imu_lidar @ inv(T_cam0_lidar),  T_imu_cam1 = T_imu_cam0 @ T_cam0_cam1
    imu.yaml (imu_tk style): a = Ta @ Ka @ (a_raw - Ba),  w = Tg @ Kg @ (w_raw - Bg)
Cameras use the Kannala-Brandt "kb4" fisheye model (= OpenCV fisheye / COLMAP OPENCV_FISHEYE).
"""
import os

import numpy as np
import yaml

# camera topic name -> index used in camera.yaml (camera_0 / camera_1)
CAMERA_ORDER = ["camera_left_main", "camera_right_main"]


def _m4(v):
    return np.asarray(v, np.float64).reshape(4, 4)


def _m3(v):
    return np.asarray(v, np.float64).reshape(3, 3)


class Calibration:
    def __init__(self, calib_dir):
        def load(name):
            p = os.path.join(calib_dir, name)
            return yaml.safe_load(open(p)) if os.path.exists(p) else None

        il = load("extrinsic_imu_lidar.yaml")
        self.T_imu_lidar = _m4(il["transform"]) if il else np.eye(4)

        imu = load("imu.yaml") or {}
        self.acc_M = _m3(imu.get("Ta", np.eye(3).ravel())) @ _m3(imu.get("Ka", np.eye(3).ravel()))
        self.gyr_M = _m3(imu.get("Tg", np.eye(3).ravel())) @ _m3(imu.get("Kg", np.eye(3).ravel()))
        self.acc_B = np.asarray(imu.get("Ba", [0, 0, 0]), np.float64)
        self.gyr_B = np.asarray(imu.get("Bg", [0, 0, 0]), np.float64)

        cl = load("extrinsic_camera_lidar.yaml")
        cam = load("camera.yaml") or {}
        self.cameras = []
        if cl and cam:
            T_imu_cam0 = self.T_imu_lidar @ np.linalg.inv(_m4(cl["transform"]))
            for i, name in enumerate(CAMERA_ORDER):
                c = cam.get(f"camera_{i}")
                if not c:
                    continue
                T_c0_ci = _m4(c.get("camera_pose", np.eye(4).ravel()))
                self.cameras.append({
                    "name": name, "index": i,
                    "model": c.get("camera_model", "kb4"),
                    "width": int(c["image_width"]), "height": int(c["image_height"]),
                    "K": np.asarray(c["intrinsic"], np.float64),          # fx fy cx cy
                    "D": np.asarray(c["distortion"], np.float64),         # k1..k4
                    "T_imu_cam": T_imu_cam0 @ T_c0_ci,
                })

    def calibrate_imu(self, gyro, acc):
        g = (gyro - self.gyr_B) @ self.gyr_M.T
        a = (acc - self.acc_B) @ self.acc_M.T
        return g, a

    def camera(self, name):
        for c in self.cameras:
            if c["name"] == name:
                return c
        raise KeyError(name)


# ------------------------------------------------------------ kb4 model ----
def kb4_project(K, D, pc):
    """Camera-frame points [N,3] -> pixel u, v and angle from optical axis (numpy or torch)."""
    fx, fy, cx, cy = K
    k1, k2, k3, k4 = D
    x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]
    lib = np if isinstance(pc, np.ndarray) else __import__("torch")
    r = lib.sqrt(x * x + y * y)
    th = lib.arctan2(r, z) if lib is np else lib.atan2(r, z)
    th2 = th * th
    td = th * (1 + th2 * (k1 + th2 * (k2 + th2 * (k3 + th2 * k4))))
    s = td / lib.clip(r, 1e-9, None) if lib is np else td / r.clamp_min(1e-9)
    return fx * s * x + cx, fy * s * y + cy, th


def kb4_unproject(K, D, u, v, iters=8):
    """Pixels -> unit rays in camera frame (numpy), Newton inversion of theta_d(theta)."""
    fx, fy, cx, cy = K
    k1, k2, k3, k4 = D
    mx, my = (u - cx) / fx, (v - cy) / fy
    td = np.sqrt(mx * mx + my * my)
    th = td.copy()
    for _ in range(iters):
        t2 = th * th
        f = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - td
        df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + 9 * k4 * t2)))
        th = th - f / df
    s = np.where(td > 1e-12, np.sin(th) / np.maximum(td, 1e-12), 1.0)
    return np.stack([mx * s, my * s, np.cos(th)], -1)

"""Stage 1 - DATAPARSE: .xbin -> lidar (body frame), calibrated IMU, camera frames, calibration."""
import csv
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..calib import Calibration
from ..util import log, write_json
from ..xbin import XBin

NAME = "ingest"


def _safe(name):
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def decode_h264(aus, out_dir, quality=95, threads=16):
    """Decode a list of (t, access_unit) to <out_dir>/<t>.jpg. Returns written count."""
    import cv2
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".h264", dir=out_dir, delete=False) as tmp:
        for _, au in aus:
            tmp.write(au)
        raw = tmp.name
    cap = cv2.VideoCapture(raw)
    n = 0
    with ThreadPoolExecutor(threads) as ex:
        futs = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if n < len(aus):
                fn = os.path.join(out_dir, f"{aus[n][0]:.6f}.jpg")
                futs.append(ex.submit(cv2.imwrite, fn, frame, [cv2.IMWRITE_JPEG_QUALITY, quality]))
            n += 1
        for f in futs:
            f.result()
    cap.release()
    os.remove(raw)
    if n != len(aus):
        log(f"  warning: {out_dir}: decoded {n} frames for {len(aus)} access units")
    return min(n, len(aus))


def run(ctx):
    cfg = ctx.cfg["ingest"]
    out = ctx.stage_dir(NAME)
    xb = XBin(ctx.xbin, verify_crc=cfg.get("verify_crc", False))
    log(f"xbin: {xb.device.get('device_model')} SN {xb.device.get('device_sn')}, "
        f"{len(xb.chunks)} chunks, firmware {xb.device.get('software_version')}")

    # ---- config + project files
    cal_dir = os.path.join(out, "calibration")
    os.makedirs(cal_dir, exist_ok=True)
    for name, data in xb.files("/config_file").items():
        open(os.path.join(cal_dir, _safe(name)), "wb").write(data)
    proj_dir = os.path.join(out, "project_data")
    os.makedirs(proj_dir, exist_ok=True)
    for name, data in xb.files("/project_data").items():
        open(os.path.join(proj_dir, _safe(name)), "wb").write(data)
    cal = Calibration(cal_dir)

    # ---- IMU
    t, g_raw, a_raw = xb.imu_raw()
    g, a = cal.calibrate_imu(g_raw, a_raw)
    np.save(os.path.join(out, "imu.npy"), np.c_[t, g, a])
    with open(os.path.join(out, "imu.csv"), "w") as f:
        f.write("t,gyro_x,gyro_y,gyro_z,acc_x,acc_y,acc_z\n")
        np.savetxt(f, np.c_[t, g, a], delimiter=",", fmt="%.6f")
    log(f"imu: {len(t)} samples @ {1 / np.median(np.diff(t)):.0f} Hz, |acc| {np.linalg.norm(a, axis=1).mean():.3f}")

    # ---- lidar (stored in the body/IMU frame, like the on-board trajectory)
    L = xb.lidar()
    R, tr = cal.T_imu_lidar[:3, :3], cal.T_imu_lidar[:3, 3]
    xyz_body = (L["xyz"].astype(np.float64) @ R.T + tr).astype(np.float32)
    ldir = os.path.join(out, "lidar")
    os.makedirs(ldir, exist_ok=True)
    np.save(os.path.join(ldir, "xyz.npy"), xyz_body)
    for k in ("intensity", "line", "toff_us", "frame_ts", "frame_start", "frame_count"):
        np.save(os.path.join(ldir, k + ".npy"), L[k])
    nf = len(L["frame_ts"])
    log(f"lidar: {nf} frames, {len(xyz_body):,} points, "
        f"{1 / np.median(np.diff(L['frame_ts'])):.1f} Hz")

    # ---- cameras
    ncam = {}
    if cfg.get("images", True):
        img_dir = os.path.join(out, "images")
        rows = []
        streams = xb.h264_streams()
        with ThreadPoolExecutor(len(streams) or 1) as ex:          # decode the cameras concurrently
            futs = {cam: ex.submit(decode_h264, aus, os.path.join(img_dir, cam), cfg.get("jpeg_quality", 95), 8)
                    for cam, aus in streams.items()}
            for cam, aus in streams.items():
                n = futs[cam].result()
                ncam[cam] = n
                rows += [(cam, f"{ts:.6f}", f"images/{cam}/{ts:.6f}.jpg") for ts, _ in aus[:n]]
                log(f"camera {cam}: {n} frames")
        with open(os.path.join(img_dir, "index.csv"), "w", newline="") as f:
            csv.writer(f).writerows([("camera", "t", "file")] + rows)

    gn = xb.gnss_raw()
    if gn:
        with open(os.path.join(out, "gnss_raw.csv"), "w") as f:
            f.write("t,topic,protobuf_hex\n")
            for ts, name, m in gn:
                f.write(f"{ts:.6f},{name},{m.hex()}\n")

    write_json(os.path.join(out, "metadata.json"), {
        "xbin": os.path.abspath(ctx.xbin), "device": xb.device, "header": xb.header,
        "topics": xb.topic_counts(), "imu_samples": len(t), "lidar_frames": nf,
        "lidar_points": int(len(xyz_body)), "images": ncam, "gnss_records": len(gn),
        "has_onboard_poses": os.path.exists(os.path.join(proj_dir, "poses.csv")),
        "t_start": float(min(t[0], L["frame_ts"][0])), "t_end": float(max(t[-1], L["frame_ts"][-1])),
    })


# ------------------------------------------------------------ loaders ----
class Scan:
    """Convenience accessor for an ingested scan directory."""

    def __init__(self, d):
        self.dir = d
        self.cal = Calibration(os.path.join(d, "calibration"))
        ld = os.path.join(d, "lidar")
        self.frame_ts = np.load(os.path.join(ld, "frame_ts.npy"))
        self.frame_start = np.load(os.path.join(ld, "frame_start.npy"))
        self.frame_count = np.load(os.path.join(ld, "frame_count.npy"))
        self._ld = ld
        self._cache = {}

    def arr(self, k):
        if k not in self._cache:
            self._cache[k] = np.load(os.path.join(self._ld, k + ".npy"), mmap_mode="r")
        return self._cache[k]

    @property
    def n_frames(self):
        return len(self.frame_ts)

    def frame(self, i):
        s, n = self.frame_start[i], self.frame_count[i]
        return {"xyz": np.asarray(self.arr("xyz")[s:s + n]),
                "intensity": np.asarray(self.arr("intensity")[s:s + n]),
                "line": np.asarray(self.arr("line")[s:s + n]),
                "time": self.frame_ts[i] + np.asarray(self.arr("toff_us")[s:s + n], np.float64) * 1e-6}

    def point_times(self):
        idx = np.repeat(np.arange(self.n_frames), self.frame_count)
        return self.frame_ts[idx] + np.asarray(self.arr("toff_us"), np.float64) * 1e-6

    def imu(self):
        return np.load(os.path.join(self.dir, "imu.npy"))

    def images(self):
        """-> {camera: (times[N], files[N])} sorted by time."""
        out = {}
        p = os.path.join(self.dir, "images", "index.csv")
        if not os.path.exists(p):
            return out
        rows = list(csv.reader(open(p)))[1:]
        for cam, t, f in rows:
            out.setdefault(cam, ([], []))
            out[cam][0].append(float(t))
            out[cam][1].append(os.path.join(self.dir, f))
        return {c: (np.array(t), f) for c, (t, f) in out.items()}

    def onboard_poses(self):
        p = os.path.join(self.dir, "project_data", "poses.csv")
        return p if os.path.exists(p) else None

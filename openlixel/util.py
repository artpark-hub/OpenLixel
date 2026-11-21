"""Shared helpers: logging, GPU selection, trajectories, point-cloud store, LAS output."""
import json
import os
import time

import numpy as np

_T0 = float(os.environ.get("OPENLIXEL_T0", time.time()))   # shared by parallel stage processes
_TAG = ""


def set_tag(tag):
    global _TAG
    _TAG = tag


def log(*a):
    tag = f" {_TAG:>8s}" if _TAG else ""
    print(f"[openlixel {time.time() - _T0:7.1f}s{tag}]", *a, flush=True)


class Timer:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *exc):
        log(f"{self.name}: {time.time() - self.t:.1f}s")


def get_device(pref="auto"):
    """'auto' -> CUDA if available, else CPU. Returns a torch.device (torch is required)."""
    import torch
    if pref == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "cuda":
        raise RuntimeError("CUDA requested but not available")
    return torch.device("cpu")


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def read_json(path):
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------ transforms ----
def quat_to_mat(q):
    """xyzw -> 3x3 (numpy, batched)."""
    q = np.asarray(q, np.float64)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - z * w); R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w); R[..., 2, 1] = 2 * (y * z + x * w); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def mat_to_quat(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()   # xyzw


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


# ------------------------------------------------------------ trajectory ----
class Trajectory:
    """Body (IMU) poses in the world frame: t [s], p [N,3], q [N,4] xyzw."""

    def __init__(self, t, p, q):
        o = np.argsort(t, kind="stable")
        self.t = np.asarray(t, np.float64)[o]
        self.p = np.asarray(p, np.float64)[o]
        q = np.asarray(q, np.float64)[o]
        # make quaternion sign continuous (needed for interpolation)
        for i in range(1, len(q)):
            if np.dot(q[i], q[i - 1]) < 0:
                q[i] = -q[i]
        self.q = q / np.linalg.norm(q, axis=1, keepdims=True)

    @classmethod
    def load_tum(cls, path):
        a = np.loadtxt(path, comments="#", ndmin=2)
        a = a[:, :8] if a.shape[1] >= 8 else a
        return cls(a[:, 0], a[:, 1:4], a[:, 4:8])

    @classmethod
    def load_csv(cls, path):
        """XGRIDS on-board poses.csv: t,x,y,z,qx,qy,qz,qw."""
        a = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
        return cls(a[:, 0], a[:, 1:4], a[:, 4:8])

    def save_tum(self, path):
        np.savetxt(path, np.c_[self.t, self.p, self.q], fmt="%.6f",
                   header="t x y z qx qy qz qw (body/IMU frame in world)")

    def __len__(self):
        return len(self.t)

    def matrices(self):
        return np.stack([make_T(R, p) for R, p in zip(quat_to_mat(self.q), self.p)])

    def at(self, t):
        """Interpolated pose(s) at t (numpy). -> R [N,3,3], p [N,3]."""
        from scipy.spatial.transform import Rotation, Slerp
        t = np.clip(np.atleast_1d(np.asarray(t, np.float64)), self.t[0], self.t[-1])
        R = Slerp(self.t, Rotation.from_quat(self.q))(t).as_matrix()
        p = np.stack([np.interp(t, self.t, self.p[:, i]) for i in range(3)], -1)
        return R, p

    def T_at(self, t):
        R, p = self.at(t)
        return make_T(R[0], p[0])

    def transform_points_torch(self, xyz, t, device):
        """GPU de-skew: move body-frame points xyz [N,3] captured at times t [N] into the
        world frame using per-point slerp interpolation. Returns float64 torch tensor."""
        import torch
        T = torch.as_tensor(self.t, dtype=torch.float64, device=device)
        P = torch.as_tensor(self.p, dtype=torch.float64, device=device)
        Q = torch.as_tensor(self.q, dtype=torch.float64, device=device)
        tt = torch.as_tensor(t, dtype=torch.float64, device=device).clamp(T[0], T[-1])
        i1 = torch.searchsorted(T, tt).clamp(1, len(T) - 1)
        i0 = i1 - 1
        a = ((tt - T[i0]) / (T[i1] - T[i0]).clamp_min(1e-12)).unsqueeze(1)
        q0, q1 = Q[i0], Q[i1]
        d = (q0 * q1).sum(1, keepdim=True)
        q1 = torch.where(d < 0, -q1, q1)
        d = d.abs().clamp(max=1.0)
        th = torch.acos(d)
        s = torch.sin(th)
        small = s < 1e-6
        w0 = torch.where(small, 1 - a, torch.sin((1 - a) * th) / s.clamp_min(1e-12))
        w1 = torch.where(small, a, torch.sin(a * th) / s.clamp_min(1e-12))
        q = w0 * q0 + w1 * q1
        q = q / q.norm(dim=1, keepdim=True)
        p = P[i0] + a * (P[i1] - P[i0])
        v = torch.as_tensor(xyz, device=device).to(torch.float64)
        u = q[:, :3]
        w = q[:, 3:4]
        c = torch.cross(u, v, dim=1)
        v = v + 2 * w * c + 2 * torch.cross(u, c, dim=1)
        return v + p


# --------------------------------------------------------- cloud store ----
CLOUD_FIELDS = {"xyz": np.float64, "intensity": np.uint16, "time": np.float64,
                "rgb": np.uint8, "cls": np.uint8, "frame": np.int32, "colored": np.bool_}


def save_cloud(d, folder):
    """Columnar point cloud: one .npy per attribute (fast, memory-mappable)."""
    os.makedirs(folder, exist_ok=True)
    for k, v in d.items():
        if v is not None:
            np.save(os.path.join(folder, k + ".npy"), np.ascontiguousarray(v))


def load_cloud(folder, mmap=False, fields=None):
    out = {}
    for fn in sorted(os.listdir(folder)):
        if fn.endswith(".npy"):
            k = fn[:-4]
            if fields is None or k in fields:
                out[k] = np.load(os.path.join(folder, fn), mmap_mode="r" if mmap else None)
    return out


def subset(d, idx):
    return {k: v[idx] for k, v in d.items()}


def voxel_keys_np(xyz, res):
    return np.floor(xyz / res).astype(np.int64)


def write_las(path, d, laz=None, crs_epsg=None):
    """Write LAS 1.4 (point format 7: xyz, intensity, gps_time, rgb, classification)."""
    import laspy
    xyz = np.asarray(d["xyz"], np.float64)
    has_rgb = "rgb" in d
    h = laspy.LasHeader(point_format=7 if has_rgb else 6, version="1.4")
    h.scales = np.array([0.001, 0.001, 0.001])
    h.offsets = np.floor(xyz.min(0)) if len(xyz) else np.zeros(3)
    if crs_epsg:
        try:
            from pyproj import CRS
            h.add_crs(CRS.from_epsg(crs_epsg))
        except Exception:
            pass
    las = laspy.LasData(h)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if "intensity" in d:
        las.intensity = np.asarray(d["intensity"]).astype(np.uint16)
    if "time" in d:
        las.gps_time = np.asarray(d["time"], np.float64)
    if has_rgb:
        rgb = np.asarray(d["rgb"]).astype(np.uint16) * 257
        las.red, las.green, las.blue = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    if "cls" in d:
        las.classification = np.asarray(d["cls"]).astype(np.uint8)
    if laz is None:
        laz = path.lower().endswith(".laz")
    las.write(path, laz_backend=laspy.LazBackend.Lazrs if laz else None) if laz else las.write(path)
    return path


def read_las(path):
    import laspy
    las = laspy.read(path)
    d = {"xyz": np.c_[las.x, las.y, las.z].astype(np.float64)}
    names = set(las.point_format.dimension_names)
    if "intensity" in names:
        d["intensity"] = np.asarray(las.intensity)
    if "gps_time" in names:
        d["time"] = np.asarray(las.gps_time)
    if "red" in names:
        rgb = np.c_[las.red, las.green, las.blue]
        d["rgb"] = (rgb // 257 if rgb.max() > 255 else rgb).astype(np.uint8)
    if "classification" in names:
        d["cls"] = np.asarray(las.classification).astype(np.uint8)
    return d


def nn_report(xyz, ref_xyz, n=300_000, seed=0):
    """Distance stats from a sample of xyz to the nearest reference point."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    R = ref_xyz if len(ref_xyz) <= 8_000_000 else ref_xyz[rng.choice(len(ref_xyz), 8_000_000, replace=False)]
    S = xyz[rng.choice(len(xyz), min(n, len(xyz)), replace=False)]
    d, _ = cKDTree(R).query(S, workers=-1)
    q = np.percentile(d, [50, 90, 95, 99])
    return {"p50": q[0], "p90": q[1], "p95": q[2], "p99": q[3],
            "within_5cm": float((d < 0.05).mean()), "within_10cm": float((d < 0.10).mean())}

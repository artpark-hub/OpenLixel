"""Gaussian-splat file I/O: standard 3DGS PLY reader and an SPZ writer (written from the
public SPZ format description, https://github.com/nianticlabs/spz, MIT).

Our splats live in the map frame: x right/east, y forward/north, z up ("RFU"). SPZ stores
Right-Up-Back (three.js convention), so the writer converts properly: positions and
orientations are rotated, and the view-dependent colour (spherical harmonics) is rotated
with the matching per-degree rotation matrices, so the splat opens upright and with correct
reflections in any spec-following SPZ viewer.
"""
import gzip
import struct

import numpy as np

SH_C0 = 0.28209479177387814
# 3DGS / gsplat real-SH basis (degree 1..3), as used by the renderer
_C1 = 0.4886025119029199
_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
_C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
       -0.4570457994644658, 1.445305721320277, -0.5900435899266435]

# change-of-basis matrices (new_coords = M @ map_coords)
FRAMES = {
    "RFU": np.eye(3),                                                   # the map frame itself
    "RUB": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),         # SPZ / three.js (y up)
    "RDF": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),         # "PLY" convention (y down)
}


def sh_basis(d, degree=3):
    """Real SH basis (without the DC term) at unit directions d (M,3) -> (M, (deg+1)^2 - 1)."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    out = [-_C1 * y, _C1 * z, -_C1 * x]
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        out += [_C2[0] * x * y, _C2[1] * y * z, _C2[2] * (2 * zz - xx - yy), _C2[3] * x * z, _C2[4] * (xx - yy)]
    if degree >= 3:
        out += [_C3[0] * y * (3 * xx - yy), _C3[1] * x * y * z, _C3[2] * y * (4 * zz - xx - yy),
                _C3[3] * z * (2 * zz - 3 * xx - 3 * yy), _C3[4] * x * (4 * zz - xx - yy),
                _C3[5] * z * (xx - yy), _C3[6] * x * (xx - 3 * yy)]
    return np.stack(out, 1)


def sh_rotation(R, degree=3):
    """(K,K) matrix A with  sh_new = sh_old @ A.T  for a scene rotated by R (K = (deg+1)^2-1).
    Fitted exactly per band by least squares on random directions (the bands do not mix)."""
    rng = np.random.default_rng(0)
    d = rng.normal(size=(512, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    Y_new = sh_basis(d, degree)                 # basis at new directions d
    Y_old = sh_basis(d @ R, degree)             # = basis at R^T d (the direction before rotation)
    A = np.zeros((Y_new.shape[1],) * 2)
    for lo, hi in [(0, 3), (3, 8), (8, 15)][:degree]:
        # colour(d) = sum_k new_k Y_k(d) = sum_k old_k Y_k(R^T d)  ->  Y_new @ A_band.T = Y_old
        sol, *_ = np.linalg.lstsq(Y_new[:, lo:hi], Y_old[:, lo:hi], rcond=None)
        A[lo:hi, lo:hi] = sol
    return A


def read_ply(path):
    """Standard 3DGS binary PLY -> dict of float32 arrays:
    xyz (N,3), f_dc (N,3), f_rest (N,K,3) coefficient-major, opacity (N,) logit,
    scale (N,3) log, rot (N,4) w,x,y,z normalised."""
    with open(path, "rb") as fh:
        props, n = [], 0
        while True:
            line = fh.readline().decode("ascii", "replace").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                t, name = line.split()[1:3]
                props.append((name, {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}[t]))
            elif line == "end_header":
                break
        a = np.frombuffer(fh.read(n * np.dtype(props).itemsize), dtype=props, count=n)
    names = a.dtype.names
    rest = sorted((c for c in names if c.startswith("f_rest_")), key=lambda c: int(c[7:]))
    k = len(rest) // 3
    f_rest = np.stack([a[c] for c in rest], 1).reshape(n, 3, k).transpose(0, 2, 1) if k else np.zeros((n, 0, 3))
    q = np.stack([a[f"rot_{i}"] for i in range(4)], 1).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True).clip(1e-12)
    return {"xyz": np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float32),
            "f_dc": np.stack([a[f"f_dc_{i}"] for i in range(3)], 1).astype(np.float32),
            "f_rest": np.ascontiguousarray(f_rest, np.float32),
            "opacity": a["opacity"].astype(np.float32),
            "scale": np.stack([a[f"scale_{i}"] for i in range(3)], 1).astype(np.float32),
            "rot": q}


def sh_degree_of(s):
    return {0: 0, 3: 1, 8: 2, 15: 3}[s["f_rest"].shape[1]]


def to_frame(s, frame="RUB", recentre=None):
    """Rotate a splat (dict from read_ply) from the map frame (RFU) into another axis convention.
    recentre: optional (3,) offset subtracted (in map coordinates) before rotating."""
    from scipy.spatial.transform import Rotation
    M = FRAMES[frame]
    xyz = s["xyz"].astype(np.float64)
    if recentre is not None:
        xyz = xyz - recentre
    out = dict(s)
    out["xyz"] = (xyz @ M.T).astype(np.float32)
    if frame != "RFU":
        Rq = Rotation.from_quat(s["rot"][:, [1, 2, 3, 0]])                   # scipy: x,y,z,w
        q = (Rotation.from_matrix(M) * Rq).as_quat()                          # new = M * old
        out["rot"] = q[:, [3, 0, 1, 2]].astype(np.float32)
        deg = sh_degree_of(s)
        if deg:
            A = sh_rotation(M, deg).astype(np.float32)
            out["f_rest"] = np.einsum("kj,njc->nkc", A, s["f_rest"]).astype(np.float32)
    return out


def write_spz(path, s, frame="RUB", fractional_bits=12, antialiased=False):
    """Write an SPZ (version 3) file. s: splat dict from read_ply (map frame). The SPZ header has
    no frame field; the format's convention is RUB, which is the default here."""
    s = to_frame(s, frame)
    n = len(s["xyz"])
    deg = sh_degree_of(s)
    # positions: 24-bit signed fixed point
    p = np.round(s["xyz"].astype(np.float64) * (1 << fractional_bits)).astype(np.int64)
    lim = (1 << 23) - 1
    if np.abs(p).max() > lim:
        raise ValueError(f"splat extends beyond +-{lim / (1 << fractional_bits):.0f} m; lower fractional_bits")
    p &= 0xFFFFFF
    pos = np.stack([p & 0xFF, (p >> 8) & 0xFF, (p >> 16) & 0xFF], -1).astype(np.uint8).reshape(n, 9)
    alpha = np.round(255.0 / (1.0 + np.exp(-s["opacity"].astype(np.float64)))).clip(0, 255).astype(np.uint8)
    col = np.round(s["f_dc"] * (0.15 * 255.0) + 127.5).clip(0, 255).astype(np.uint8)
    scl = np.round((s["scale"] + 10.0) * 16.0).clip(0, 255).astype(np.uint8)
    # rotation: "smallest three" (index of the largest component + three 10-bit magnitudes + signs)
    q = s["rot"][:, [1, 2, 3, 0]].astype(np.float64)                          # x,y,z,w
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    il = np.abs(q).argmax(1)
    q *= np.where(q[np.arange(n), il] < 0, -1.0, 1.0)[:, None]
    comp = il.astype(np.uint32)
    for i in range(4):
        m = il != i
        mag = (511.0 * np.abs(q[:, i]) / np.sqrt(0.5) + 0.5).astype(np.uint32).clip(0, 511)
        neg = (q[:, i] < 0).astype(np.uint32)
        comp = np.where(m, (comp << 10) | (neg << 9) | mag, comp)
    rot = comp.astype("<u4").view(np.uint8).reshape(n, 4)
    parts = [pos.tobytes(), alpha.tobytes(), col.tobytes(), scl.tobytes(), rot.tobytes()]
    if deg:
        k = s["f_rest"].shape[1]
        sh = np.round(s["f_rest"].reshape(n, k * 3).astype(np.float64) * 128.0) + 128.0
        bucket = np.full(k * 3, 16.0)
        bucket[:9] = 8.0                                                      # degree 1: 5 bits
        sh = np.floor((sh + bucket / 2) / bucket) * bucket
        parts.append(sh.clip(0, 255).astype(np.uint8).tobytes())
    hdr = struct.pack("<IIIBBBB", 0x5053474E, 3, n, deg, fractional_bits, 1 if antialiased else 0, 0)
    with gzip.open(path, "wb", compresslevel=6) as fh:
        fh.write(hdr)
        for b in parts:
            fh.write(b)
    return path


def ply_to_spz(ply, spz=None, **kw):
    spz = spz or ply[:-4] + ".spz"
    return write_spz(spz, read_ply(ply), **kw)

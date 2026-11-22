"""Format and georeferencing tests (no GPU, no scan data): env/bin/python -m pytest tests -q"""
import json
import os
import struct

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from openlixel import splat_io as S
from openlixel import tiles3d


def random_splat(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    q = Rotation.random(n, random_state=seed).as_quat()[:, [3, 0, 1, 2]]
    return {"xyz": rng.uniform(-50, 50, (n, 3)).astype(np.float32), "f_dc": rng.normal(0, 0.8, (n, 3)).astype(np.float32),
            "f_rest": rng.normal(0, 0.2, (n, 15, 3)).clip(-0.9, 0.9).astype(np.float32),
            "opacity": rng.normal(0, 2, n).astype(np.float32), "scale": rng.uniform(-6, -1, (n, 3)).astype(np.float32),
            "rot": q.astype(np.float32)}


def test_sh_rotation_is_exact():
    R = Rotation.random(random_state=3).as_matrix()
    A = S.sh_rotation(R)
    rng = np.random.default_rng(1)
    c = rng.normal(size=15)
    d = rng.normal(size=(500, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    assert np.abs(S.sh_basis(d) @ c - S.sh_basis(d @ R.T) @ (A @ c)).max() < 1e-9


def test_sh_flip_matches_spz_sign_table():
    A = S.sh_rotation(S.FRAMES["RDF"] @ S.FRAMES["RUB"].T)
    want = [-1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1]
    assert np.allclose(A, np.diag(want), atol=1e-9)


@pytest.mark.parametrize("frame", ["RUB", "RFU"])
def test_spz_roundtrip(tmp_path, frame):
    s = random_splat()
    p = str(tmp_path / "t.spz")
    S.write_spz(p, s, frame=frame)
    r = S.read_spz(p, frame=frame)
    assert np.abs(r["xyz"] - s["xyz"]).max() < 2.5e-4                    # 1/4096 m grid
    assert np.abs(r["scale"] - s["scale"]).max() < 1 / 32 + 1e-6
    assert np.abs(r["f_dc"] - s["f_dc"].clip(-3.33, 3.33)).max() < 0.014
    sig = lambda x: 1 / (1 + np.exp(-x))
    assert np.abs(sig(r["opacity"]) - sig(s["opacity"])).max() < 0.0025
    assert np.abs((r["rot"] * s["rot"]).sum(1)).min() > 0.999
    assert np.median(np.abs(r["f_rest"] - s["f_rest"])) < 0.04


def test_spz_header(tmp_path):
    import gzip
    p = str(tmp_path / "h.spz")
    S.write_spz(p, random_splat(10))
    magic, ver, n, deg, fb, flags, _ = struct.unpack("<IIIBBBB", gzip.open(p).read(16))
    assert (magic, ver, n, deg, fb) == (0x5053474E, 3, 10, 3, 12)


def test_tiles_readback(tmp_path):
    rng = np.random.default_rng(0)
    n = 200_000
    xyz = np.c_[rng.uniform(0, 40, n), rng.uniform(0, 30, n), rng.uniform(0, 4, n)]
    rgb = rng.integers(0, 255, (n, 3), dtype=np.uint8)
    st = tiles3d.write_tileset(str(tmp_path), xyz, rgb, rng.integers(0, 4000, n), np.full(n, 2), max_points=20_000)
    ts = json.load(open(tmp_path / "tileset.json"))
    tot = 0

    def walk(t):
        nonlocal tot
        b = open(tmp_path / t["content"]["uri"], "rb").read()
        magic, ver, L, fj, fb, bj, bb = struct.unpack("<4sIIIIII", b[:28])
        assert magic == b"pnts" and L == len(b) and (28 + fj) % 8 == 0 and (28 + fj + fb) % 8 == 0
        ft = json.loads(b[28:28 + fj])
        m = ft["POINTS_LENGTH"]
        q = np.frombuffer(b, "<u2", m * 3, 28 + fj).reshape(m, 3)
        p = np.array(ft["QUANTIZED_VOLUME_OFFSET"]) + q / 65535 * np.array(ft["QUANTIZED_VOLUME_SCALE"])
        bx = np.array(t["boundingVolume"]["box"])
        assert (np.abs(p - bx[:3]) <= np.array([bx[3], bx[7], bx[11]]) + 1e-2).all()
        tot += m
        for c in t.get("children", []):
            walk(c)
    walk(ts["root"])
    assert tot == n == st["points"]


def test_control_point_georef_recovers_transform():
    from openlixel.stages.georef import fit_control_points, site_scale_factor
    rng = np.random.default_rng(0)
    A = rng.uniform(-40, 40, (6, 3))
    epsg, t = 32643, np.array([778000.0, 1436000.0, 905.0])         # UTM 43N, near the zone edge
    k = site_scale_factor(epsg, t[0], t[1], t[2])
    assert 1.0002 < k < 1.0008                                      # ~400-700 ppm away from 1
    yaw = np.radians(37.0)
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]) @ np.diag([k, k, 1])
    B = A @ R.T + t
    geo = fit_control_points(A, B, epsg)
    assert geo["rms_m"] < 1e-4 and abs(geo["yaw_deg"] - 37.0) < 1e-5     # scale taken at the points, not t


def test_usd_roundtrip(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdVol
    from openlixel.usd_export import write_usd
    s = random_splat(100)
    p = str(tmp_path / "s.usdc")
    write_usd(p, np.zeros(3), points={"xyz": s["xyz"].astype(np.float64), "rgb": np.full((100, 3), 128, np.uint8)}, splat=s)
    st = Usd.Stage.Open(p)
    assert UsdGeom.GetStageUpAxis(st) == "Z"
    sp = UsdVol.ParticleField3DGaussianSplat(st.GetPrimAtPath("/World/Splat"))
    assert len(sp.GetPositionsAttr().Get()) == 100
    sh = UsdVol.ParticleFieldSphericalHarmonicsAttributeAPI(sp.GetPrim()).GetRadianceSphericalHarmonicsCoefficientsAttr().Get()
    assert len(sh) == 100 * 16


def test_volume_of_known_block(tmp_path):
    from openlixel.edit import volume
    from openlixel.util import write_las
    g = np.mgrid[-3:3:0.01, -3:3:0.01].reshape(2, -1).T
    floor = np.c_[g, np.zeros(len(g))]
    top = g[(np.abs(g) <= 1).all(1)]                                  # 2 x 2 m block, 1 m high
    block = np.c_[top, np.ones(len(top))]
    ceiling = np.c_[g, np.full(len(g), 3.0)]
    xyz = np.r_[floor, block, ceiling]
    out = tmp_path / "output"; out.mkdir()
    n = len(xyz)
    write_las(str(out / "map.las"), {"xyz": xyz, "intensity": np.zeros(n, np.uint16), "time": np.zeros(n),
                                     "rgb": np.zeros((n, 3), np.uint8), "cls": np.ones(n, np.uint8)})
    json.dump({"files": {"map": str(out / "map.las")}}, open(out / "summary.json", "w"))
    poly = [[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]]
    v = volume(str(tmp_path), poly, zrange=[-0.5, 2.0])               # clip box keeps the ceiling out
    assert abs(v["fill_m3"] - 4.0) < 0.15 and v["cut_m3"] < 0.01 and v["coverage"] > 0.95
    assert volume(str(tmp_path), poly)["fill_m3"] > 40                 # without it: up to the ceiling


def test_polygon_and_box_edit_masks():
    from openlixel.edit import edit_masks
    import torch
    g = np.mgrid[0:10:0.1, 0:10:0.1, 0:3:0.5].reshape(3, -1).T
    tri = [[0, 0], [10, 0], [0, 10]]                                   # lower-left half of the square
    keep, _ = edit_masks(g, [{"op": "delete", "polygon": tri, "zrange": [0, 1.2]}], "points", torch.device("cpu"))
    inside = (g[:, 0] + g[:, 1] < 10) & (g[:, 2] <= 1.2)
    assert (~keep == inside).mean() > 0.995                            # boundary points may go either way
    keep, cls = edit_masks(g, [{"op": "classify", "class": 6, "box": [[0, 0, 0], [5, 5, 3]]}], "points", torch.device("cpu"))
    assert keep.all() and (cls == 6).sum() == ((g[:, :2] <= 5).all(1)).sum()

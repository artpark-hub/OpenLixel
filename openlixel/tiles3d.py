"""OGC 3D Tiles (1.0) point-cloud tileset writer, written from the public specification
(https://github.com/CesiumGS/3d-tiles). Streams in CesiumJS, the three.js 3DTilesRenderer,
Unreal/Unity Cesium plugins, ArcGIS, QGIS and our web viewer.

Level of detail: an octree with additive refinement. Each node keeps one random point per
small voxel (node size / `res`) of the points that reach it; the rest go down to its
children. A node with few enough points keeps them all and becomes a leaf. Every tile is a
.pnts file with 16-bit quantised positions, RGB, and intensity + classification in the batch
table (for styling in Cesium).
"""
import json
import os
import struct

import numpy as np

from .util import log


def _pad(b, n=8, fill=b" "):
    return b + fill * ((-len(b)) % n)


def write_pnts(path, xyz, lo, size, rgb=None, intensity=None, cls=None):
    """One .pnts tile. xyz (n,3) float64 in the tileset frame; quantised inside the cube
    [lo, lo + size]."""
    n = len(xyz)
    q = np.round((xyz - lo) / size * 65535.0).clip(0, 65535).astype("<u2")
    ft = {"POINTS_LENGTH": n, "POSITION_QUANTIZED": {"byteOffset": 0},
          "QUANTIZED_VOLUME_OFFSET": [float(v) for v in lo], "QUANTIZED_VOLUME_SCALE": [float(size)] * 3}
    binary = _pad(q.tobytes(), 8, b"\0")
    if rgb is not None:
        ft["RGB"] = {"byteOffset": len(binary)}
        binary = _pad(binary + np.ascontiguousarray(rgb, np.uint8).tobytes(), 8, b"\0")
    bt, bbin = {}, b""
    if intensity is not None:
        bt["Intensity"] = {"byteOffset": len(bbin), "componentType": "UNSIGNED_SHORT", "type": "SCALAR"}
        bbin = _pad(bbin + np.asarray(intensity).clip(0, 65535).astype("<u2").tobytes(), 8, b"\0")
    if cls is not None:
        bt["Classification"] = {"byteOffset": len(bbin), "componentType": "UNSIGNED_BYTE", "type": "SCALAR"}
        bbin = _pad(bbin + np.asarray(cls, np.uint8).tobytes(), 8, b"\0")
    ftj = _pad(json.dumps(ft, separators=(",", ":")).encode(), 8)
    btj = _pad(json.dumps(bt, separators=(",", ":")).encode(), 8) if bt else b""
    # header is 28 bytes; pad the feature-table JSON so the binary body starts 8-byte aligned
    ftj += b" " * ((-(28 + len(ftj))) % 8)
    total = 28 + len(ftj) + len(binary) + len(btj) + len(bbin)
    with open(path, "wb") as fh:
        fh.write(b"pnts" + struct.pack("<IIIIII", 1, total, len(ftj), len(binary), len(btj), len(bbin)))
        fh.write(ftj + binary + btj + bbin)


def ecef_transform(geo, centre_local, extent):
    """4x4 matrix taking map-frame coordinates to Earth-centred (ECEF, EPSG:4978) metres.
    geo: georef transform.json dict (map -> UTM/EPSG + MSL height). Fitted as an affine map
    over the scene's box, which is exact to well under a millimetre for a building-sized scan
    (it absorbs the grid convergence and scale factor of the projection)."""
    from pyproj import Transformer
    R, t, epsg = np.array(geo["R"]), np.array(geo["t"]), int(geo["epsg"])
    und = float(geo.get("undulation_m", 0.0)) if geo.get("vertical", "msl") == "msl" else 0.0
    g = np.array(np.meshgrid(*[[-0.5, 0.0, 0.5]] * 3)).reshape(3, -1).T * extent + centre_local
    proj = g @ R.T + t
    tf = Transformer.from_crs(epsg, 4326, always_xy=True)
    lon, lat = tf.transform(proj[:, 0], proj[:, 1])
    to_ecef = Transformer.from_crs(4979, 4978, always_xy=True)
    X, Y, Z = to_ecef.transform(lon, lat, proj[:, 2] + und)
    E = np.c_[X, Y, Z]
    Ah = np.c_[g, np.ones(len(g))]
    sol, *_ = np.linalg.lstsq(Ah, E, rcond=None)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = sol[:3].T, sol[3]
    err = np.abs(Ah @ sol - E).max()
    return T, float(err)


def write_tileset(out_dir, xyz, rgb=None, intensity=None, cls=None, max_points=50_000, res=128,
                  ecef=None, extras=None, seed=0):
    """Write tileset.json + tiles/*.pnts. xyz: (N,3) float64 map coordinates (z up).
    ecef: optional 4x4 map->ECEF matrix; written as tileset_ecef.json (for Cesium / GIS) next
    to the local tileset.json (for local viewers). Returns a stats dict."""
    os.makedirs(os.path.join(out_dir, "tiles"), exist_ok=True)
    xyz = np.asarray(xyz, np.float64)
    n = len(xyz)
    lo_all, hi_all = xyz.min(0), xyz.max(0)
    size0 = float((hi_all - lo_all).max()) * 1.0001 + 1e-3
    lo0 = (lo_all + hi_all) / 2 - size0 / 2
    order = np.random.default_rng(seed).permutation(n)          # random sampling inside voxels
    rem = order
    nodes = {}                                                   # (L, ix, iy, iz) -> point indices
    L = 0
    while len(rem):
        cell = size0 / (1 << L)
        p = xyz[rem]
        nc = np.floor((p - lo0) / cell).astype(np.int64).clip(0, (1 << L) - 1)
        nkey = (nc[:, 0] << 42) | (nc[:, 1] << 21) | nc[:, 2]
        uk, inv, cnt = np.unique(nkey, return_inverse=True, return_counts=True)
        leaf = cnt[inv] <= max_points
        if (res << L) >= (1 << 21):                              # key-width limit (degenerate data)
            leaf[:] = True
        sel = leaf.copy()
        inner = np.nonzero(~leaf)[0]
        if len(inner):
            vr = res << L                                        # voxels per axis at this level
            vc = np.floor((p[inner] - lo0) / (size0 / vr)).astype(np.int64).clip(0, vr - 1)
            bits = int(vr - 1).bit_length()
            vkey = (vc[:, 0] << (2 * bits)) | (vc[:, 1] << bits) | vc[:, 2]
            _, first = np.unique(vkey, return_index=True)        # first in random order
            sel[inner[first]] = True
        take = np.nonzero(sel)[0]
        tk = nkey[take]
        o = np.argsort(tk, kind="stable")
        tk, take = tk[o], take[o]
        bounds = np.r_[0, np.nonzero(np.diff(tk))[0] + 1, len(tk)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            k = int(tk[a])
            nodes[(L, k >> 42, (k >> 21) & 0x1FFFFF, k & 0x1FFFFF)] = rem[take[a:b]]
        rem = rem[~sel]
        L += 1
    depth = L

    def cell_box(key):
        L, ix, iy, iz = key
        c = size0 / (1 << L)
        lo = lo0 + np.array([ix, iy, iz]) * c
        return lo, c

    # tight bounding boxes from the points of each node's subtree (bottom-up)
    tight = {}
    for key in sorted(nodes, key=lambda k: -k[0]):
        idx = nodes[key]
        lo, hi = xyz[idx].min(0), xyz[idx].max(0)
        if key in tight:
            lo, hi = np.minimum(lo, tight[key][0]), np.maximum(hi, tight[key][1])
        tight[key] = (lo, hi)
        if key[0]:
            par = (key[0] - 1, key[1] >> 1, key[2] >> 1, key[3] >> 1)
            if par in tight:
                tight[par] = (np.minimum(tight[par][0], lo), np.maximum(tight[par][1], hi))
            else:
                tight[par] = (lo, hi)
    children = {}
    for key in nodes:
        if key[0]:
            children.setdefault((key[0] - 1, key[1] >> 1, key[2] >> 1, key[3] >> 1), []).append(key)

    for key, idx in nodes.items():
        lo, c = cell_box(key)
        idx = np.sort(idx)
        write_pnts(os.path.join(out_dir, "tiles", "%d-%d-%d-%d.pnts" % key), xyz[idx], lo, c,
                   None if rgb is None else rgb[idx], None if intensity is None else intensity[idx],
                   None if cls is None else cls[idx])

    def tile(key):
        lo, hi = tight[key]
        ctr, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-3)
        kids = children.get(key, [])
        err = (size0 / (1 << key[0])) / res * 2.0 if kids else 0.0
        t = {"boundingVolume": {"box": [*ctr.tolist(), float(half[0]), 0, 0, 0, float(half[1]), 0, 0, 0, float(half[2])]},
             "geometricError": err, "content": {"uri": "tiles/%d-%d-%d-%d.pnts" % key}}
        if kids:
            t["children"] = [tile(k) for k in sorted(kids)]
        return t

    root = tile((0, 0, 0, 0))
    root["refine"] = "ADD"
    meta = {"generator": "OpenLixel", "points": int(n), "depth": depth, "tiles": len(nodes)}
    if extras:
        meta.update(extras)
    ts = {"asset": {"version": "1.0", "generator": "OpenLixel", "extras": meta},
          "geometricError": root["geometricError"] * 2 or 1.0, "root": root}
    with open(os.path.join(out_dir, "tileset.json"), "w") as fh:
        json.dump(ts, fh, separators=(",", ":"))
    if ecef is not None:
        ts["root"] = dict(root, transform=np.asarray(ecef).T.reshape(-1).tolist())   # column-major
        with open(os.path.join(out_dir, "tileset_ecef.json"), "w") as fh:
            json.dump(ts, fh, separators=(",", ":"))
    size = sum(os.path.getsize(os.path.join(out_dir, "tiles", f)) for f in os.listdir(os.path.join(out_dir, "tiles")))
    log(f"  3D Tiles: {n:,} points in {len(nodes):,} tiles, depth {depth}, {size / 1e6:.0f} MB")
    return {"points": int(n), "tiles": len(nodes), "depth": depth, "bytes": int(size),
            "ecef": ecef is not None}

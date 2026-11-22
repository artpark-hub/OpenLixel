"""Edits made in the web viewer, applied on the cluster to the full-resolution outputs.

WORK/edits.json:  {"edits": [{"op": "delete" | "keep" | "classify", "box": [[x0,y0,z0], [x1,y1,z1]],
                              "class": 2, "layers": ["points", "splat", "mesh"]}, ...]}
A region is either an axis-aligned "box" (the viewer's clip box) or a "polygon" [[x,y],...]
(drawn with the Area tool) extruded vertically, optionally limited by "zrange": [z0, z1].
All coordinates are in the map frame. Edits are always
applied to the untouched originals (moved to output/original/ on the first apply), so the list
can be changed or emptied and re-applied at any time. Point tests run on the GPU when one is
available. Afterwards the publish stage rebuilds the viewer data (3D Tiles, SPZ, USD).

Volume: volume(work, polygon) -> fill / cut between the map's top surface and a base plane
through the polygon corners, from the full-resolution map."""
import json
import os
import shutil

import numpy as np

from .util import log, read_json, write_json

POINT_LAYERS = ("map", "map_thin")


def _in_box(xyz, box, dev):
    import torch
    lo, hi = np.asarray(box[0], np.float64), np.asarray(box[1], np.float64)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    c = (lo + hi) / 2                                  # centre first: float32 keeps mm precision
    X = torch.as_tensor(np.asarray(xyz, np.float64) - c, dtype=torch.float32, device=dev)
    h = torch.as_tensor((hi - lo) / 2, dtype=torch.float32, device=dev)
    return (X.abs() <= h).all(1).cpu().numpy()


def _in_region(xyz, e, dev):
    if "polygon" in e:
        poly = np.asarray(e["polygon"], np.float64)[:, :2]
        lo, hi = poly.min(0), poly.max(0)
        m = np.all((xyz[:, :2] >= lo) & (xyz[:, :2] <= hi), 1)
        if e.get("zrange"):
            m &= (xyz[:, 2] >= min(e["zrange"])) & (xyz[:, 2] <= max(e["zrange"]))
        idx = np.nonzero(m)[0]
        m[idx] = _point_in_polygon(np.asarray(xyz)[idx, :2], poly)
        return m
    return _in_box(xyz, e["box"], dev)


def edit_masks(xyz, edits, layer, dev):
    """-> (keep mask, {index: new class}) for points / Gaussians / vertices of one layer."""
    keep = np.ones(len(xyz), bool)
    cls = np.full(len(xyz), -1, np.int16)
    for e in edits:
        if layer not in e.get("layers", ["points", "splat", "mesh"]):
            continue
        inside = _in_region(xyz, e, dev)
        if e["op"] == "delete":
            keep &= ~inside
        elif e["op"] == "keep":
            keep &= inside
        elif e["op"] == "classify":
            cls[inside] = int(e["class"])
    return keep, cls


def _originals(out):
    """Move the products edits apply to into output/original/ once; return {name: original path}."""
    orig = os.path.join(out, "original")
    os.makedirs(orig, exist_ok=True)
    s = read_json(os.path.join(out, "summary.json"))
    files = {k: v for k, v in s["files"].items() if v.endswith((".las", ".laz", ".e57"))}
    for f in ("splat.ply", "mesh.ply"):
        if os.path.exists(os.path.join(out, f)) or os.path.exists(os.path.join(orig, f)):
            files[f] = os.path.join(out, f)
    res = {}
    for k, p in files.items():
        o = os.path.join(orig, os.path.basename(p))
        if not os.path.exists(o) and os.path.exists(p):
            shutil.move(p, o)
        if os.path.exists(o):
            res[k] = (o, p)
    return res, s


def apply_edits(ctx, edits):
    from .util import read_las, write_las
    out = os.path.join(ctx.work, "output")
    dev = ctx.device
    files, summary = _originals(out)
    geo = summary.get("georef") if summary.get("georeferenced") else None
    to_map = (lambda x: (x - np.array(geo["t"])) @ np.linalg.inv(np.array(geo["R"])).T) if geo else (lambda x: x)
    rep = {"edits": len(edits)}
    edited_map = None
    for k, (src, dst) in files.items():
        if src.endswith((".las", ".laz")):
            d = read_las(src)
            keep, cls = edit_masks(to_map(d["xyz"]), edits, "points", dev)
            if "cls" in d:
                d["cls"] = np.where(cls >= 0, cls, d["cls"]).astype(d["cls"].dtype)
            d = {kk: v[keep] for kk, v in d.items()}
            write_las(dst, d, crs_epsg=summary.get("crs_epsg") if geo else None)
            rep[os.path.basename(dst)] = {"points": int(keep.sum()), "removed": int((~keep).sum()),
                                          "reclassified": int((cls[keep] >= 0).sum())}
            log(f"  {os.path.basename(dst)}: {keep.sum():,} points kept, {(~keep).sum():,} removed")
            if k == "map":
                edited_map = d
    for k, (src, dst) in files.items():
        if src.endswith(".e57") and edited_map is not None:
            from .stages.export import write_e57
            write_e57(dst, edited_map, os.path.basename(dst)[:-4])
        elif k == "splat.ply":
            from .splat_io import read_ply
            s = read_ply(src)
            keep, _ = edit_masks(s["xyz"], edits, "splat", dev)
            _write_splat_subset(src, dst, keep)
            rep["splat"] = {"gaussians": int(keep.sum()), "removed": int((~keep).sum())}
            log(f"  splat: {keep.sum():,} Gaussians kept, {(~keep).sum():,} removed")
        elif k == "mesh.ply":
            import trimesh
            m = trimesh.load(src, process=False)
            keep, _ = edit_masks(np.asarray(m.vertices), edits, "mesh", dev)
            fk = keep[m.faces].all(1)
            m.update_faces(fk)
            m.remove_unreferenced_vertices()
            m.export(dst)
            rep["mesh"] = {"triangles": int(fk.sum()), "removed": int((~fk).sum())}
            log(f"  mesh: {fk.sum():,} triangles kept")
    write_json(os.path.join(out, "edits_applied.json"), {"edits": edits, "result": rep})
    return rep


def _write_splat_subset(src, dst, keep):
    """Copy a binary PLY keeping only the selected vertices (any property layout)."""
    with open(src, "rb") as fh:
        head = []
        while True:
            line = fh.readline()
            head.append(line)
            if line.strip() == b"end_header":
                break
        props = [ln.split()[1:3] for ln in head if ln.startswith(b"property")]
        size = {b"float": 4, b"double": 8, b"uchar": 1, b"int": 4, b"uint": 4, b"short": 2, b"ushort": 2}
        stride = sum(size[t] for t, _ in props)
        n = next(int(ln.split()[-1]) for ln in head if ln.startswith(b"element vertex"))
        data = np.frombuffer(fh.read(n * stride), np.uint8).reshape(n, stride)[keep]
    head = [b"element vertex %d\n" % len(data) if ln.startswith(b"element vertex") else ln for ln in head]
    with open(dst, "wb") as fh:
        fh.write(b"".join(head))
        fh.write(data.tobytes())


def run_edit(work, cfg, edits_path=None, publish=True):
    from .pipeline import Context, _run_stage
    meta = os.path.join(work, "01_ingest", "metadata.json")
    xbin = json.load(open(meta)).get("xbin", "") if os.path.exists(meta) else ""
    ctx = Context(xbin, work, cfg)
    edits = read_json(edits_path or os.path.join(work, "edits.json")).get("edits", [])
    log(f"applying {len(edits)} edit(s) to {work}/output")
    rep = apply_edits(ctx, edits)
    if publish:
        _run_stage(xbin, work, cfg, sorted(k for k, v in cfg["stages"].items() if v), "publish")
    return rep


# ---------------------------------------------------------------- volume
def volume(work, polygon, cell=0.02, source="map_thin", zrange=None):
    """Fill/cut volume inside a polygon (map frame, corners from the viewer): top surface = highest
    point per cell (within zrange, e.g. the viewer's clip box: indoors that keeps ceilings out),
    base = least-squares plane through the corners."""
    return _volume(work, np.asarray(polygon, np.float64), cell, source, zrange)


def _volume(work, poly, cell, source, zrange=None):
    from .util import read_las
    out = os.path.join(work, "output")
    s = read_json(os.path.join(out, "summary.json"))
    path = s["files"].get(source) or s["files"]["map"]
    d = read_las(path)
    xyz = d["xyz"]
    geo = s.get("georef") if s.get("georeferenced") else None
    if geo:
        xyz = (xyz - np.array(geo["t"])) @ np.linalg.inv(np.array(geo["R"])).T
    lo, hi = poly[:, :2].min(0), poly[:, :2].max(0)
    sel = np.all((xyz[:, :2] >= lo) & (xyz[:, :2] <= hi), 1)
    if zrange is not None:
        sel &= (xyz[:, 2] >= min(zrange)) & (xyz[:, 2] <= max(zrange))
    p = xyz[sel]
    inside = _point_in_polygon(p[:, :2], poly[:, :2])
    p = p[inside]
    A = np.c_[poly[:, 0], poly[:, 1], np.ones(len(poly))]
    plane, *_ = np.linalg.lstsq(A, poly[:, 2], rcond=None)               # z = a x + b y + c
    ij = np.floor((p[:, :2] - lo) / cell).astype(np.int64)
    key = ij[:, 0] * 1_000_003 + ij[:, 1]
    order = np.lexsort((-p[:, 2], key))
    first = np.r_[True, key[order][1:] != key[order][:-1]]
    top = p[order][first]                                                 # highest point per cell
    cx = lo[0] + (np.floor((top[:, 0] - lo[0]) / cell) + 0.5) * cell
    cy = lo[1] + (np.floor((top[:, 1] - lo[1]) / cell) + 0.5) * cell
    dz = top[:, 2] - (plane[0] * cx + plane[1] * cy + plane[2])
    a = cell * cell
    x, y = poly[:, 0], poly[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    covered = len(top) * a
    return {"fill_m3": float(dz[dz > 0].sum() * a), "cut_m3": float(-dz[dz < 0].sum() * a),
            "plan_area_m2": float(area), "coverage": float(min(1.0, covered / max(area, 1e-9))),
            "cell_m": cell, "points": int(len(p)), "source": os.path.basename(path)}


def _point_in_polygon(pts, poly):
    """Even-odd rule, vectorised over points."""
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi, xj, yj = poly[i, 0], poly[i, 1], poly[j, 0], poly[j, 1]
        cross = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / np.where(yj != yi, yj - yi, 1e-12) + xi)
        inside ^= cross
        j = i
    return inside

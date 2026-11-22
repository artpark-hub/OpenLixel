"""Shareable outputs from the finished run (reads only output/, so it also works on runs whose
intermediates were deleted):

  output/web/          static web viewer: streamed point cloud (3D Tiles), Gaussian splat,
                       mesh, trajectory, measurement tools. Host the folder anywhere, or
                       `openlixel serve output/web`.
  output/web/data/tiles/tileset.json      OGC 3D Tiles point cloud (local frame)
  output/web/data/tiles/tileset_ecef.json same tiles placed on the globe (when georeferenced)
  output/splat.spz     compressed Gaussian splat (SPZ; ~12x smaller than the PLY)
  output/scene.usdc    OpenUSD scene: map points + mesh + Gaussian splat
"""
import json
import os
import shutil

import numpy as np

from ..util import Trajectory, log, read_json, read_las, write_json

NAME = "publish"
WEB_SRC = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web")


def _link_or_copy(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy(src, dst)


def _georef(out):
    s = read_json(os.path.join(out, "summary.json"))
    g = s.get("georef") if s.get("georeferenced") else None
    return s, g


def web_mesh(tm, colors, max_faces):
    """Quadric-decimated copy of the mesh for the browser; vertex colours carried over from the
    nearest original vertex."""
    import trimesh
    if len(tm.faces) <= max_faces:
        return tm
    try:
        import fast_simplification
    except ImportError:
        log("  (fast-simplification not installed: web mesh at full resolution)")
        return tm
    V, F = np.asarray(tm.vertices, np.float32), np.asarray(tm.faces)
    v2, f2 = fast_simplification.simplify(V, F, target_count=int(max_faces))
    m = trimesh.Trimesh(v2, f2, process=False)
    if colors is not None:
        from scipy.spatial import cKDTree
        _, nn = cKDTree(V).query(v2, workers=-1)
        m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.asarray(colors)[nn])
    return m


def install_viewer(web):
    """Copy the viewer (HTML/JS + vendored libraries) into a web folder."""
    os.makedirs(web, exist_ok=True)
    for f in ("index.html", "viewer.js"):
        shutil.copy(os.path.join(WEB_SRC, f), os.path.join(web, f))
    if os.path.exists(os.path.join(web, "vendor")):
        shutil.rmtree(os.path.join(web, "vendor"))
    shutil.copytree(os.path.join(WEB_SRC, "vendor"), os.path.join(web, "vendor"))


def run(ctx):
    cfg = ctx.cfg[NAME]
    from .export import output_dir
    out = output_dir(ctx)
    summary, geo = _georef(out)
    web = os.path.join(out, "web")
    data = os.path.join(web, "data")
    os.makedirs(data, exist_ok=True)
    rep = {}

    # ---- map (back in the map frame if export georeferenced it)
    cloud = read_las(summary["files"]["map"])
    if geo is not None:
        R, t = np.array(geo["R"]), np.array(geo["t"])
        cloud["xyz"] = (cloud["xyz"] - t) @ np.linalg.inv(R).T   # inverse of x -> R x + t (R may include scale)
    xyz = cloud["xyz"]
    lo, hi = xyz.min(0), xyz.max(0)
    centre = (lo + hi) / 2
    scene = {"name": cfg.get("title") or os.path.basename(os.path.normpath(ctx.work)),
             "points": int(len(xyz)), "bbox": [lo.tolist(), hi.tolist()], "layers": {},
             "georef": None, "stats": {}}
    scene["view_bbox"] = [np.percentile(xyz, 0.5, 0).tolist(), np.percentile(xyz, 99.5, 0).tolist()]   # ignores stray points
    gnd = cloud["cls"] == 2 if "cls" in cloud else None
    scene["floor_z"] = float(np.median(xyz[gnd, 2]) if gnd is not None and gnd.sum() > 1000 else np.percentile(xyz[:, 2], 2))
    if geo is not None:
        scene["georef"] = {"epsg": geo["epsg"], "R": geo["R"], "t": geo["t"], "rms_m": geo.get("rms_m")}
    for k in ("slam", "colorize"):
        if k in summary:
            scene["stats"][k] = {kk: v for kk, v in summary[k].items() if isinstance(v, (int, float, str))}

    if cfg.get("tiles", True):
        from ..tiles3d import ecef_transform, write_tileset
        tdir = os.path.join(data, "tiles")
        if os.path.exists(tdir):
            shutil.rmtree(tdir)
        T = None
        if geo is not None:
            T, err = ecef_transform(geo, centre, hi - lo)
            log(f"  ECEF placement: affine fit error {err * 1000:.3f} mm")
        it = cloud.get("intensity")
        st = write_tileset(tdir, xyz, cloud.get("rgb"), it, cloud.get("cls"),
                           max_points=cfg["tiles_max_points"], res=cfg["tiles_res"], ecef=T,
                           extras={"frame": "map (x right, y forward, z up), metres"})
        scene["layers"]["pointcloud"] = {"url": "data/tiles/tileset.json",
                                         "intensity_range": [float(np.percentile(it, 1)), float(np.percentile(it, 99))]
                                         if it is not None else None,
                                         "has_rgb": cloud.get("rgb") is not None, **st}
        rep["tiles"] = st

    # ---- Gaussian splat
    ply = os.path.join(out, "splat.ply")
    splat = None
    if os.path.exists(ply) and (cfg.get("spz", True) or cfg.get("usd_splat", True)):
        from .. import splat_io
        splat = splat_io.read_ply(ply)
        if cfg.get("spz", True):
            spz = splat_io.write_spz(os.path.join(out, "splat.spz"), splat)
            _link_or_copy(spz, os.path.join(data, "splat.spz"))
            scene["layers"]["splat"] = {"url": "data/splat.spz", "gaussians": int(len(splat["xyz"])),
                                        "frame": "RUB"}
            rep["spz"] = {"file": spz, "bytes": os.path.getsize(spz), "ply_bytes": os.path.getsize(ply)}
            log(f"  SPZ: {len(splat['xyz']):,} Gaussians, {os.path.getsize(spz) / 1e6:.1f} MB "
                f"(PLY {os.path.getsize(ply) / 1e6:.0f} MB)")

    # ---- mesh
    mesh = None
    mply = os.path.join(out, "mesh.ply")
    if os.path.exists(mply) and (cfg.get("web_mesh", True) or cfg.get("usd_mesh", True)):
        import trimesh
        tm = trimesh.load(mply, process=False)
        col = tm.visual.vertex_colors if tm.visual.kind == "vertex" else None
        mesh = {"vertices": np.asarray(tm.vertices), "faces": np.asarray(tm.faces), "colors": col}
        if cfg.get("web_mesh", True):
            glb = os.path.join(data, "mesh.glb")
            wm = web_mesh(tm, col, cfg["web_mesh_faces"])
            wm.export(glb)
            scene["layers"]["mesh"] = {"url": "data/mesh.glb", "triangles": int(len(wm.faces))}
            rep["mesh_glb_bytes"] = os.path.getsize(glb)
            log(f"  web mesh: {len(wm.faces):,} triangles (of {len(tm.faces):,}), {os.path.getsize(glb) / 1e6:.0f} MB")

    # ---- trajectory (output/trajectory.txt is georeferenced when the map is)
    tp = os.path.join(out, "trajectory.txt")
    if os.path.exists(tp):
        tr = Trajectory.load_tum(tp)
        p = tr.p
        if geo is not None:
            p = (p - np.array(geo["t"])) @ np.linalg.inv(np.array(geo["R"])).T
        step = max(1, len(p) // cfg["trajectory_points"])
        scene["layers"]["trajectory"] = {"points": np.round(p[::step], 3).tolist(),
                                         "length_m": float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())}

    # ---- 360 panoramas (web-sized copies + positions in the map frame)
    pdir = os.path.join(out, "panoramas")
    if cfg.get("panoramas", True) and os.path.exists(os.path.join(pdir, "poses.csv")):
        import cv2
        rows = np.atleast_2d(np.loadtxt(os.path.join(pdir, "poses.csv"), delimiter=","))
        wdir = os.path.join(data, "pano")
        if os.path.exists(wdir):
            shutil.rmtree(wdir)
        os.makedirs(wdir)
        items = []
        W = int(cfg.get("pano_width", 2048))

        def one(r):
            src = os.path.join(pdir, f"{r[0]:.6f}.jpg")
            im = cv2.imread(src)
            if im is None:
                return None
            if im.shape[1] > W:
                im = cv2.resize(im, (W, W // 2), interpolation=cv2.INTER_AREA)
            name = f"{r[0]:.6f}.jpg"
            cv2.imwrite(os.path.join(wdir, name), im, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return {"url": f"data/pano/{name}", "p": [round(float(v), 3) for v in r[1:4]], "yaw": round(float(r[4]), 5)}
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as ex:
            items = [x for x in ex.map(one, rows) if x]
        scene["layers"]["panoramas"] = {"items": items, "frame": "z up, column centre = scanner heading (yaw)"}
        log(f"  360 panoramas: {len(items)} for the web viewer")

    write_json(os.path.join(data, "scene.json"), scene)
    install_viewer(web)
    rep["web"] = web

    # ---- OpenUSD
    if cfg.get("usd", True):
        from ..usd_export import write_usd
        pts = None
        if cfg.get("usd_points", True):
            from .filter import voxel_first
            k = voxel_first(xyz, cfg["usd_points_voxel"], ctx.device) if cfg["usd_points_voxel"] > 0 else slice(None)
            pts = {"xyz": xyz[k], "rgb": cloud["rgb"][k] if "rgb" in cloud else None}
        origin = np.round(centre, 0)
        # geometry stays in the map frame; the georeference (map -> EPSG) is recorded as metadata
        usd = os.path.join(out, "scene.usdc")
        write_usd(usd, origin, points=pts, mesh=mesh if cfg.get("usd_mesh", True) else None,
                  splat=splat if cfg.get("usd_splat", True) else None,
                  point_width=max(cfg["usd_points_voxel"], 0.005),
                  meta={"generator": "OpenLixel", "frame": "map (z up, metres)",
                        "epsg": geo["epsg"] if geo else "local",
                        "map_to_epsg_R": json.dumps(geo["R"]) if geo else "",
                        "map_to_epsg_t": json.dumps(geo["t"]) if geo else ""})
        rep["usd"] = {"file": usd, "bytes": os.path.getsize(usd)}
        log(f"  USD: {usd} ({os.path.getsize(usd) / 1e6:.0f} MB)")

    write_json(os.path.join(ctx.stage_dir(NAME), "report.json"), rep)
    log(f"publish: web viewer in {web}  (openlixel serve {web})")

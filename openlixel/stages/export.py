"""Final output: LAS 1.4 / LAZ map (+ optional voxel-thinned copy) and trajectory."""
import os
import shutil

import numpy as np

from ..util import load_cloud, log, read_json, write_json, write_las

NAME = "export"


def output_dir(ctx):
    d = os.path.join(ctx.work, "output")
    os.makedirs(d, exist_ok=True)
    return d


def write_e57(path, d, name):
    """ASTM E57 point cloud (xyz, intensity 0-1, RGB) via libE57Format (pye57)."""
    import pye57
    xyz = np.asarray(d["xyz"], np.float64)
    data = {"cartesianX": xyz[:, 0], "cartesianY": xyz[:, 1], "cartesianZ": xyz[:, 2]}
    if "intensity" in d:
        it = np.asarray(d["intensity"], np.float64)
        data["intensity"] = it / max(1.0, float(it.max()))
    if "rgb" in d:
        rgb = np.asarray(d["rgb"], np.uint8)
        data["colorRed"], data["colorGreen"], data["colorBlue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    if os.path.exists(path):
        os.remove(path)
    e = pye57.E57(path, mode="w")
    e.write_scan_raw(data, name=name)
    e.close()
    return path


def final_cloud(ctx, fields=("xyz", "intensity", "time", "rgb", "cls")):
    """The exported map in the map frame (before georeferencing) -> (cloud dict, source stage)."""
    cfg = ctx.cfg["export"]
    src, src_stage = ctx.latest_cloud(NAME)
    cloud = load_cloud(src, fields=set(fields) | {"cls"})
    if "cls" in cloud and cfg.get("drop_classes"):
        keep = ~np.isin(cloud["cls"], cfg["drop_classes"])
        cloud = {k: v[keep] for k, v in cloud.items()}
    if cfg.get("voxel", 0) > 0:
        from .filter import voxel_first
        k = voxel_first(cloud["xyz"], cfg["voxel"], ctx.device)
        cloud = {kk: v[k] for kk, v in cloud.items()}
    return cloud, src_stage


def run(ctx):
    cfg = ctx.cfg["export"]
    cloud, src_stage = final_cloud(ctx)
    out = output_dir(ctx)
    ext = "laz" if cfg["format"] == "laz" else "las"
    from .filter import voxel_first
    epsg = cfg.get("crs_epsg") or None
    from .georef import load_transform
    geo = load_transform(ctx)
    if geo is not None:
        R, t, epsg = geo
        cloud["xyz"] = cloud["xyz"] @ R.T + t
        log(f"map written in EPSG:{epsg} (GNSS georeference)")
    main = write_las(os.path.join(out, f"{cfg['name']}.{ext}"), cloud, crs_epsg=epsg)
    log(f"wrote {main}: {len(cloud['xyz']):,} points ({os.path.getsize(main) / 1e9:.2f} GB) from {src_stage}")
    files = {"map": main}
    if cfg.get("also_voxel", 0) > 0:
        k = voxel_first(cloud["xyz"], cfg["also_voxel"], ctx.device)
        thin = {kk: v[k] for kk, v in cloud.items()}
        tag = f"{int(round(cfg['also_voxel'] * 100))}cm"
        p = write_las(os.path.join(out, f"{cfg['name']}_{tag}.{ext}"), thin, crs_epsg=epsg)
        log(f"wrote {p}: {len(thin['xyz']):,} points")
        files["map_thin"] = p
    if cfg.get("e57"):
        files["e57"] = write_e57(os.path.join(out, f"{cfg['name']}.e57"), cloud, cfg["name"])
        log(f"wrote {files['e57']} ({os.path.getsize(files['e57']) / 1e9:.2f} GB)")
    traj = os.path.join(ctx.stage_dir("slam", create=False), "trajectory.tum")
    gtraj = os.path.join(ctx.stage_dir("georef", create=False), "trajectory_georef.tum")
    if os.path.exists(traj):
        shutil.copy(gtraj if geo is not None and os.path.exists(gtraj) else traj, os.path.join(out, "trajectory.txt"))
    summary = {"files": files, "points": int(len(cloud["xyz"])), "source_stage": src_stage,
               "crs_epsg": epsg, "georeferenced": geo is not None}
    for s in ("slam", "dynamic", "filter", "denoise", "colorize", "georef"):
        p = os.path.join(ctx.stage_dir(s, create=False), "report.json" if s != "georef" else "transform.json")
        if os.path.exists(p):
            summary[s] = read_json(p)
    write_json(os.path.join(out, "summary.json"), summary)

"""GNSS-LIO / georeferencing: put the map into real-world coordinates from RTK fixes.

Input: the K1's gnss.csv (timestamp,status,latitude,longitude,altitude,gnss_type,undulation,
pdop,hdop,vdop,var_x2,var_y2,var_z2,satellite_num,satellite_utc), found in the scan's
project_data/ (next to the .xbin or inside it), or georef.gnss_csv.
The RTK antenna position on the trajectory is p(t) + R(t) @ lever_arm (extrinsic_rtk.yaml).
GLIM's map is gravity aligned, so map -> projected CRS is a 4-DoF transform (yaw + xyz),
fitted robustly (iteratively reweighted, outliers rejected). That is also well posed on
straight-line walks, where a full 6-DoF fit would be under-determined.
Output: transform.json, used by export (LAS gets real-world coordinates + CRS).
If there are no usable fixes the stage records that and the map stays local.
"""
import os

import numpy as np
import yaml

from ..util import Trajectory, log, write_json

NAME = "georef"


def find_gnss_csv(ctx):
    c = ctx.cfg["georef"].get("gnss_csv")
    cands = [c] if c else []
    cands += [os.path.join(ctx.stage_dir("ingest", create=False), "project_data", "gnss.csv"),
              os.path.join(os.path.dirname(os.path.abspath(ctx.xbin)), "project_data", "gnss.csv"),
              os.path.join(os.path.dirname(os.path.abspath(ctx.xbin)), "gnss.csv")]
    for p in cands:
        if p and os.path.exists(p) and os.path.getsize(p) > 0:
            return p
    return None


def read_gnss(path):
    rows = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.strip().split(",")
        try:
            rows.append([float(x) if x not in ("", "nan") else np.nan for x in p[:13]])
        except ValueError:
            continue
    a = np.array(rows, np.float64).reshape(-1, 13) if rows else np.zeros((0, 13))
    cols = ["t", "status", "lat", "lon", "alt", "gnss_type", "undulation", "pdop", "hdop", "vdop",
            "var_x", "var_y", "var_z"]
    return {k: a[:, i] for i, k in enumerate(cols)}


def utm_epsg(lat, lon):
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def fit_4dof(A, B, iters=10, min_sigma=0.05):
    """Robust yaw + translation mapping A -> B (both gravity aligned). Returns R, t, inlier mask."""
    w = np.ones(len(A))
    for _ in range(iters):
        ma = (A[:, :2] * w[:, None]).sum(0) / w.sum()
        mb = (B[:, :2] * w[:, None]).sum(0) / w.sum()
        a2, b2 = A[:, :2] - ma, B[:, :2] - mb
        s = (w * (a2[:, 0] * b2[:, 1] - a2[:, 1] * b2[:, 0])).sum()
        c = (w * (a2[:, 0] * b2[:, 0] + a2[:, 1] * b2[:, 1])).sum()
        yaw = np.arctan2(s, c)
        R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        t = np.zeros(3)
        t[:2] = mb - R[:2, :2] @ ma
        t[2] = np.average(B[:, 2] - A[:, 2], weights=w)
        r = np.linalg.norm(A @ R.T + t - B, axis=1)
        sig = max(min_sigma, 1.4826 * np.median(r[w > 0]) if (w > 0).any() else min_sigma)
        w = np.where(r < 3 * sig, 1.0 / np.maximum(1.0, r / sig), 0.0)      # Huber + 3-sigma cut
        if w.sum() < 3:
            break
    return R, t, w > 0


def run(ctx):
    cfg = ctx.cfg["georef"]
    d = ctx.stage_dir(NAME)
    out = {"ok": False}
    path = find_gnss_csv(ctx)
    g = read_gnss(path) if path else {"t": np.zeros(0)}
    if len(g["t"]) == 0:
        log("no GNSS fixes in this scan -> map stays in local coordinates")
        write_json(os.path.join(d, "transform.json"), dict(out, reason="no gnss data"))
        return
    good = np.isin(g["status"], cfg["status"]) & np.isfinite(g["lat"]) & np.isfinite(g["lon"])
    if cfg.get("max_sigma", 0) > 0 and np.isfinite(g["var_x"]).any():
        sig = np.sqrt(np.nan_to_num(g["var_x"], nan=0) + np.nan_to_num(g["var_y"], nan=0))
        good &= sig <= cfg["max_sigma"]
    log(f"GNSS: {len(g['t'])} records, {good.sum()} usable (status in {cfg['status']}) from {path}")
    traj = Trajectory.load_tum(os.path.join(ctx.stage_dir("slam", create=False), "trajectory.tum"))
    good &= (g["t"] >= traj.t[0]) & (g["t"] <= traj.t[-1])
    if good.sum() < cfg["min_fixes"]:
        log(f"only {good.sum()} usable fixes overlap the trajectory (need {cfg['min_fixes']}) -> local coordinates")
        write_json(os.path.join(d, "transform.json"), dict(out, reason="too few fixes", fixes=int(good.sum())))
        return
    from pyproj import Transformer
    lat, lon = g["lat"][good], g["lon"][good]
    epsg = int(cfg.get("crs_epsg") or utm_epsg(np.median(lat), np.median(lon)))
    tf = Transformer.from_crs(4326, epsg, always_xy=True)
    E, N = tf.transform(lon, lat)
    h = g["alt"][good] + (np.nan_to_num(g["undulation"][good]) if cfg["vertical"] == "ellipsoid" else 0.0)
    B = np.c_[E, N, h]
    rtk = yaml.safe_load(open(os.path.join(ctx.stage_dir("ingest", create=False), "calibration", "extrinsic_rtk.yaml")))
    lever = np.asarray(rtk.get("xyz_custom") if rtk.get("customized") else rtk.get("xyz_default", [0, 0, 0]), float)
    R_b, p_b = traj.at(g["t"][good])
    A = p_b + np.einsum("nij,j->ni", R_b, lever)               # antenna in the map frame
    span = np.ptp(A[:, :2], axis=0).max()
    if span < cfg["min_span_m"]:
        log(f"GNSS fixes span only {span:.1f} m (< {cfg['min_span_m']} m): heading unobservable -> local coordinates")
        write_json(os.path.join(d, "transform.json"), dict(out, reason="span too small", span_m=float(span)))
        return
    R, t, inl = fit_4dof(A, B)
    res = np.linalg.norm(A[inl] @ R.T + t - B[inl], axis=1)
    rms = float(np.sqrt((res ** 2).mean()))
    yaw = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    out = {"ok": rms <= cfg["max_rms_m"], "epsg": epsg, "R": R.tolist(), "t": t.tolist(), "yaw_deg": yaw,
           "fixes_used": int(inl.sum()), "fixes_rejected": int((~inl).sum()), "rms_m": rms,
           "max_residual_m": float(res.max()), "lever_arm_m": lever.tolist(), "vertical": cfg["vertical"],
           "undulation_m": float(np.nan_to_num(np.nanmedian(g["undulation"][good]))) if np.isfinite(g["undulation"][good]).any() else 0.0,
           "gnss_csv": path}
    write_json(os.path.join(d, "transform.json"), out)
    Tm = np.eye(4); Tm[:3, :3] = R; Tm[:3, 3] = t
    geo = Trajectory(traj.t, traj.p @ R.T + t, traj.q)        # orientation kept in map frame
    geo.save_tum(os.path.join(d, "trajectory_georef.tum"))
    log(f"georeferenced to EPSG:{epsg} with {inl.sum()} fixes ({(~inl).sum()} rejected): "
        f"RMS {rms * 100:.1f} cm, heading {yaw:.2f} deg" + ("" if out["ok"] else "  -> RMS too high, NOT applied"))


def load_transform(ctx):
    """-> (R, t, epsg) when a valid georeference exists, else None."""
    p = os.path.join(ctx.stage_dir(NAME, create=False), "transform.json")
    if not (ctx.cfg["stages"].get(NAME) and ctx.has(NAME) and os.path.exists(p)):
        return None
    import json
    j = json.load(open(p))
    if not j.get("ok"):
        return None
    return np.array(j["R"]), np.array(j["t"]), j["epsg"]


def load_transform_full(ctx):
    """-> the whole transform.json dict when a valid georeference exists, else None."""
    p = os.path.join(ctx.stage_dir(NAME, create=False), "transform.json")
    if load_transform(ctx) is None:
        return None
    import json
    return json.load(open(p))

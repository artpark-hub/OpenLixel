"""Processing report: a self-contained HTML page per run (output/report.html) with the scan,
device, per-stage results, accuracy indicators, timings, a trajectory plot and previews."""
import base64
import html
import io
import json
import os
import time

import numpy as np

from .util import Trajectory, load_cloud, log


def _read(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _img_tag(png_bytes, alt, width="100%"):
    return f'<img alt="{html.escape(alt)}" style="width:{width};border-radius:6px" ' \
           f'src="data:image/png;base64,{base64.b64encode(png_bytes).decode()}">'


def _trajectory_png(traj):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5), dpi=110)
    ax.plot(traj.p[:, 0], traj.p[:, 1], color="#1f6feb", lw=1.2)
    ax.plot(*traj.p[0, :2], "o", color="#2ea043", label="start")
    ax.plot(*traj.p[-1, :2], "s", color="#cf222e", label="end")
    ax.set_aspect("equal"); ax.grid(alpha=0.25); ax.legend(loc="best")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_title("Scanner trajectory (top view)")
    b = io.BytesIO(); fig.tight_layout(); fig.savefig(b, format="png"); plt.close(fig)
    return b.getvalue()


def _preview_pngs(xyz, rgb, cls):
    import cv2
    rng = np.random.default_rng(0)
    if len(xyz) > 6_000_000:
        k = rng.choice(len(xyz), 6_000_000, replace=False)
        xyz, rgb = xyz[k], rgb[k]
        cls = cls[k] if cls is not None else None
    lo, hi = np.percentile(xyz[:, :2], 1, axis=0) - 1, np.percentile(xyz[:, :2], 99, axis=0) + 1
    m = np.all((xyz[:, :2] >= lo) & (xyz[:, :2] <= hi), axis=1)
    xyz, rgb = xyz[m], rgb[m]
    cls = cls[m] if cls is not None else None
    zg = np.median(xyz[cls == 2, 2]) if cls is not None and (cls == 2).sum() > 1000 else np.percentile(xyz[:, 2], 2)
    out = []
    for axes, depth, keep, flip in (([0, 1], 2, xyz[:, 2] < zg + 2.3, False), ([0, 2], 1, np.ones(len(xyz), bool), True)):
        P, C = xyz[keep], rgb[keep]
        res = max(np.ptp(P[:, axes], axis=0)) / 1400
        ij = np.floor((P[:, axes] - P[:, axes].min(0)) / res).astype(np.int64)
        W, H = ij.max(0) + 1
        d = P[:, depth] * (-1 if flip else 1)
        o = np.argsort(d)
        img = np.full((H, W, 3), 245, np.uint8)
        img[H - 1 - ij[o, 1], ij[o, 0]] = C[o]
        ok, png = cv2.imencode(".png", img[:, :, ::-1])
        out.append(png.tobytes())
    return out


def write(ctx, pipeline_report=None):
    from .config import STAGES
    t0 = time.time()
    out_dir = os.path.join(ctx.work, "output")
    os.makedirs(out_dir, exist_ok=True)
    sd = lambda s: ctx.stage_dir(s, create=False)
    meta = _read(os.path.join(sd("ingest"), "metadata.json"))
    rep = {s: _read(os.path.join(sd(s), "report.json")) for s in STAGES}
    rep["georef"] = _read(os.path.join(sd("georef"), "transform.json"))
    timing = pipeline_report or _read(os.path.join(ctx.work, "report.json"))
    summary = _read(os.path.join(out_dir, "summary.json"))
    dev = meta.get("device", {})

    rows = []
    add = lambda k, v: rows.append((k, v))
    dur = (meta.get("t_end", 0) - meta.get("t_start", 0)) / 60 if meta else 0
    add("Scan file", os.path.basename(meta.get("xbin", ctx.xbin)))
    add("Device", f"{dev.get('device_model', '?')} · SN {dev.get('device_sn', '?')} · firmware {dev.get('software_version', '?')}")
    add("Capture", f"{dur:.1f} min · {meta.get('lidar_frames', 0):,} lidar frames · {meta.get('lidar_points', 0):,} points · "
                   f"{sum((meta.get('images') or {}).values()):,} camera frames")
    traj_p = os.path.join(sd("slam"), "trajectory.tum")
    traj = Trajectory.load_tum(traj_p) if os.path.exists(traj_p) else None
    if traj is not None:
        L = float(np.linalg.norm(np.diff(traj.p, axis=0), axis=1).sum())
        add("Trajectory", f"{L:.0f} m path · start–end gap {np.linalg.norm(traj.p[-1] - traj.p[0]):.2f} m · "
                          f"{rep['slam'].get('submaps', '?')} submaps")
    vo = rep["slam"].get("vs_onboard")
    if vo:
        add("SLAM vs K1 on-board trajectory", f"ATE RMSE {vo['ate_rmse_m'] * 1000:.1f} mm (max {vo['ate_max_m'] * 1000:.1f} mm)")
    if rep["dynamic"]:
        add("Moving objects removed", f"{rep['dynamic'].get('dynamic_points', 0):,} points")
    f = rep["filter"]
    if f:
        add("Noise removed", f"{f.get('density_outliers', 0) + f.get('sor_outliers', 0):,} points · ground "
                             f"{f.get('ground', 0):,} points" + (f" · scanner ~{f['sensor_height_m']:.2f} m above ground"
                                                                 if f.get("sensor_height_m") else ""))
    dn = rep["denoise"]
    if dn:
        add("Best-measurement selection + denoise", f"{dn.get('points_in', 0):,} → {dn.get('points', 0):,} points · "
                                                    f"median move {dn.get('move_median_mm', 0):.1f} mm")
    if rep["sfm"]:
        s = rep["sfm"]
        add("Camera refinement (SfM)", f"{s.get('accepted', 0)}/{s.get('refined', 0)} images corrected · reprojection "
                                       f"{s.get('median_reproj_px_before', 0):.2f} → {s.get('median_reproj_px_after', 0):.2f} px")
    if rep["colorize"]:
        c = rep["colorize"]
        add("Colour", f"{c.get('colored_fraction', 0) * 100:.1f}% of points from {c.get('images', 0)} images · exposure "
                      f"gains {c.get('gain_min', 1):.2f}–{c.get('gain_max', 1):.2f}")
    g = rep["georef"]
    add("Coordinates", f"EPSG:{g['epsg']} from {g['fixes_used']} RTK fixes (RMS {g['rms_m'] * 100:.1f} cm)" if g.get("ok")
        else f"local (scan start = origin){' — ' + g['reason'] if g.get('reason') else ''}")
    if rep["mesh"]:
        add("Mesh", f"{rep['mesh'].get('vertices', 0):,} vertices · {rep['mesh'].get('triangles', 0):,} triangles")
    if rep["pano"]:
        add("Panoramas", f"{rep['pano'].get('panoramas', 0)} × 360°")
    if rep["splat"]:
        sp = rep["splat"]
        add("Gaussian splat", f"{sp.get('gaussians', 0):,} Gaussians · held-out PSNR {sp.get('psnr', 0):.2f} dB · "
                              f"SSIM {sp.get('ssim', 0):.3f}")
    if rep.get("publish"):
        pb = rep["publish"]
        bits = ["web viewer in output/web (openlixel serve)"]
        if pb.get("tiles"):
            bits.append(f"3D Tiles: {pb['tiles']['tiles']:,} tiles")
        if pb.get("spz"):
            bits.append(f"splat.spz {pb['spz']['bytes'] / 1e6:.0f} MB")
        if pb.get("usd"):
            bits.append(f"scene.usdc {pb['usd']['bytes'] / 1e6:.0f} MB")
        add("Published", " · ".join(bits))

    # accuracy indicator that needs no reference: wall/floor plane thickness of the final map
    imgs = []
    try:
        try:
            src, _ = ctx.latest_cloud("export")
            cl = load_cloud(src, fields={"xyz", "rgb", "cls"})
        except RuntimeError:                     # intermediates deleted: use the exported map
            from .util import read_las
            cl = read_las(summary["files"]["map"])
        import sys
        sys.path.insert(0, os.path.join(ctx.project_root, "tools"))
        from crispness import thickness
        rng = np.random.default_rng(0)
        sub = cl["xyz"][rng.choice(len(cl["xyz"]), min(len(cl["xyz"]), 8_000_000), replace=False)]
        th, n = thickness(sub, 0.25)
        add("Surface sharpness", f"plane thickness median {np.median(th) * 1000:.1f} mm · weighted "
                                 f"{np.average(th, weights=n) * 1000:.1f} mm ({len(th):,} planar 25 cm cells)")
        add("Final map", f"{summary.get('points', len(cl['xyz'])):,} points")
        if "rgb" in cl:
            imgs = _preview_pngs(cl["xyz"], cl["rgb"], cl.get("cls"))
    except Exception as e:                       # report must never fail the pipeline
        log(f"report: preview/sharpness skipped ({e.__class__.__name__}: {e})")

    files = sorted(fn for fn in os.listdir(out_dir) if not fn.startswith("report"))
    tim = [(k, v) for k, v in timing.items() if not k.startswith("_")]
    css = ("body{font-family:system-ui,Segoe UI,Roboto,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;"
           "color:#1f2328;background:#fff}h1{margin-bottom:0}.sub{color:#59636e;margin-top:4px}table{border-collapse:"
           "collapse;width:100%;margin:12px 0}td,th{border-bottom:1px solid #d1d9e0;padding:6px 8px;text-align:left;"
           "vertical-align:top}th{background:#f6f8fa}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}"
           "code{background:#f6f8fa;padding:1px 4px;border-radius:4px}")
    h = [f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
         f"<title>OpenLixel report</title><style>{css}</style></head><body>",
         f"<h1>OpenLixel processing report</h1><p class='sub'>{html.escape(os.path.basename(ctx.work))} · generated "
         f"{time.strftime('%Y-%m-%d %H:%M')}</p>",
         "<h2>Summary</h2><table>" + "".join(f"<tr><th style='width:28%'>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>"
                                            for k, v in rows) + "</table>"]
    if traj is not None or imgs:
        h.append("<h2>Views</h2><div class='grid'>")
        if traj is not None:
            h.append(f"<div>{_img_tag(_trajectory_png(traj), 'trajectory')}</div>")
        if imgs:
            h.append(f"<div>{_img_tag(imgs[0], 'top view below 2.3 m')}<p class='sub'>Top view (below 2.3 m above ground)</p></div>")
            h.append(f"<div style='grid-column:1/3'>{_img_tag(imgs[1], 'side view')}<p class='sub'>Side view</p></div>")
        h.append("</div>")
    if tim:
        h.append("<h2>Timings</h2><table><tr><th>Stage</th><th>Time</th></tr>" +
                 "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>" for k, v in tim) +
                 (f"<tr><th>wall clock</th><th>{html.escape(str(timing.get('_wall_clock', '')))}</th></tr>" if timing.get("_wall_clock") else "") +
                 "</table>")
    h.append("<h2>Output files</h2><ul>" + "".join(f"<li><code>{html.escape(fn)}</code></li>" for fn in files) + "</ul>")
    h.append("<p class='sub'>OpenLixel · open-source processing for XGRIDS Lixel scans · Apache-2.0</p></body></html>")
    path = os.path.join(out_dir, "report.html")
    with open(path, "w") as fh:
        fh.write("\n".join(h))
    log(f"report: {path} ({time.time() - t0:.0f}s)")
    return path

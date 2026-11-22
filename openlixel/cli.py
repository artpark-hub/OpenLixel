"""openlixel - open-source Linux/GPU processing of XGRIDS Lixel .xbin scans into LAS maps.

    python -m openlixel run SCAN.xbin -o WORKDIR [--config cfg.yaml] [--set a.b=v ...]
                            [--only s1,s2] [--force s1|all] [--until stage] [--extras]
    python -m openlixel fuse WORKDIR1 WORKDIR2 ... -o FUSED_DIR
    python -m openlixel info SCAN.xbin
    python -m openlixel report WORKDIR
    python -m openlixel publish WORKDIR        web viewer + 3D Tiles + SPZ + USD from WORKDIR/output
    python -m openlixel serve WORKDIR [--port 8000] [--edit]   viewer + volume API (+ edits applied on the cluster)
    python -m openlixel edit WORKDIR             apply WORKDIR/edits.json to the outputs and re-publish
    python -m openlixel spz SPLAT.ply [-o out.spz]
    python -m openlixel georef WORKDIR --points gcp.csv --epsg 32643   georeference from control points
    python -m openlixel stages
"""
import argparse
import json
import os
import sys

from .config import STAGES, load_config
from .pipeline import Context, run_pipeline
from .util import log


def main(argv=None):
    ap = argparse.ArgumentParser(prog="openlixel", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="process one .xbin")
    r.add_argument("xbin")
    r.add_argument("-o", "--out", required=True, help="work/output directory")
    r.add_argument("--config")
    r.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    r.add_argument("--only", help="comma-separated stages to run (ignores enable flags)")
    r.add_argument("--force", default="", help="comma-separated stages to re-run, or 'all'")
    r.add_argument("--until", help="stop after this stage")
    r.add_argument("--extras", action="store_true", help="also run sfm, mesh, pano (upsample: --only upsample)")
    r.add_argument("--splat", action="store_true", help="also train a 3D Gaussian splat (needs a CUDA toolkit)")
    r.add_argument("--device", choices=["auto", "cuda", "cpu"])

    f = sub.add_parser("fuse", help="merge several processed scans (MAPFUSION)")
    f.add_argument("works", nargs="+")
    f.add_argument("-o", "--out", required=True)
    f.add_argument("--config")
    f.add_argument("--set", action="append", default=[])

    rp = sub.add_parser("report", help="(re)write WORKDIR/output/report.html")
    rp.add_argument("work")

    pb = sub.add_parser("publish", help="(re)build the web viewer, 3D Tiles, SPZ and USD from WORKDIR/output")
    pb.add_argument("work")
    pb.add_argument("--config")
    pb.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")

    sv = sub.add_parser("serve", help="serve the web viewer (+ volume API, + editing with --edit)")
    sv.add_argument("dir", help="WORKDIR, WORKDIR/output or WORKDIR/output/web")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to share on the network")
    sv.add_argument("--edit", action="store_true", help="allow viewers to save edits and apply them")
    sv.add_argument("--pbs", choices=["auto", "yes", "no"], default="auto", help="apply edits via qsub GPU jobs")

    ed = sub.add_parser("edit", help="apply WORKDIR/edits.json (viewer edits) and re-publish")
    ed.add_argument("work")
    ed.add_argument("--edits", help="edits JSON (default WORKDIR/edits.json)")
    ed.add_argument("--no-publish", action="store_true")
    ed.add_argument("--config")
    ed.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")

    gr = sub.add_parser("georef", help="georeference a finished run from surveyed control points")
    gr.add_argument("work")
    gr.add_argument("--points", required=True, help="CSV: name,x,y,z (map, from the viewer's Point tool),E,N,H")
    gr.add_argument("--epsg", type=int, required=True, help="CRS of E,N (e.g. 32643 = UTM 43N)")
    gr.add_argument("--undulation", type=float, default=0.0, help="geoid undulation (m), for the elevation factor")
    gr.add_argument("--no-publish", action="store_true")
    gr.add_argument("--config")
    gr.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")

    sz = sub.add_parser("spz", help="convert a 3DGS .ply to .spz")
    sz.add_argument("ply")
    sz.add_argument("-o", "--out")

    i = sub.add_parser("info", help="print what is inside a .xbin")
    i.add_argument("xbin")

    sub.add_parser("stages", help="list pipeline stages")

    a = ap.parse_args(argv)

    if a.cmd == "stages":
        for k, s in enumerate(STAGES, 1):
            print(f"{k:2d} {s}")
        return 0

    if a.cmd == "info":
        from .xbin import XBin
        xb = XBin(a.xbin)
        print("device:", xb.device)
        for name, n in sorted(xb.topic_counts().items()):
            if n:
                print(f"  {name:28s} {n:8d} messages")
        return 0

    if a.cmd == "report":
        from .report import write
        meta = os.path.join(a.work, "01_ingest", "metadata.json")
        xbin = json.load(open(meta)).get("xbin", "") if os.path.exists(meta) else ""
        write(Context(xbin, a.work, load_config()))
        return 0

    if a.cmd == "serve":
        from .server import serve
        serve(a.dir, a.host, a.port, a.edit, a.pbs)
        return 0

    if a.cmd == "spz":
        from .splat_io import ply_to_spz
        print(ply_to_spz(a.ply, a.out))
        return 0

    cfg = load_config(a.config, a.set)

    if a.cmd == "edit":
        from .edit import run_edit
        print(json.dumps(run_edit(a.work, cfg, a.edits, publish=not a.no_publish), indent=1))
        return 0

    if a.cmd == "georef":
        from .stages import georef as G
        names, A, B = G.read_control_points(a.points)
        geo = G.fit_control_points(A, B, a.epsg, a.undulation)
        print(f"{len(names)} control points -> EPSG:{a.epsg}: RMS {geo['rms_m'] * 100:.1f} cm, "
              f"heading {geo['yaw_deg']:.3f} deg, grid scale {geo['scale_factor']:.6f}")
        for n, r in zip(names, geo["residuals_m"]):
            print(f"  {n:12s} residual dE {r[0] * 100:6.1f}  dN {r[1] * 100:6.1f}  dH {r[2] * 100:6.1f} cm")
        meta = os.path.join(a.work, "01_ingest", "metadata.json")
        xbin = json.load(open(meta)).get("xbin", "") if os.path.exists(meta) else ""
        ctx = Context(xbin, a.work, cfg)
        G.apply_to_outputs(ctx, geo)
        if not a.no_publish:
            from .pipeline import _run_stage
            _run_stage(xbin, a.work, cfg, sorted(k for k, v in cfg["stages"].items() if v), "publish")
        return 0

    if a.cmd == "publish":
        from .pipeline import _run_stage
        meta = os.path.join(a.work, "01_ingest", "metadata.json")
        xbin = json.load(open(meta)).get("xbin", "") if os.path.exists(meta) else ""
        _run_stage(xbin, a.work, cfg, sorted(k for k, v in cfg["stages"].items() if v), "publish")
        return 0

    if a.cmd == "fuse":
        from .stages.fusion import fuse
        fuse(a.works, a.out, cfg)
        return 0

    if a.extras:
        for s in ("sfm", "mesh", "pano"):
            cfg["stages"][s] = True
    if a.splat:
        cfg["stages"]["splat"] = True
    if a.device:
        cfg["device"] = a.device
    if not os.path.exists(a.xbin):
        sys.exit(f"no such file: {a.xbin}")
    ctx = Context(a.xbin, a.out, cfg)
    # '+' is accepted as separator too (qsub -v splits values on commas)
    only = [s.strip() for s in a.only.replace("+", ",").split(",") if s.strip()] if a.only else None
    force = [s.strip() for s in a.force.replace("+", ",").split(",") if s.strip()]
    for s in (only or []) + [x for x in force if x != "all"]:
        if s not in STAGES:
            sys.exit(f"unknown stage '{s}'. Stages: {', '.join(STAGES)}")
    run_pipeline(ctx, only=only, force=force, until=a.until)
    return 0


if __name__ == "__main__":
    sys.exit(main())

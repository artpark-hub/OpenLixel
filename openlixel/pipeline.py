"""Pipeline runner: executes stages in order with resumable, per-stage output folders."""
import hashlib
import importlib
import json
import os
import time
import traceback

from .config import STAGES
from .util import log, write_json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Context:
    def __init__(self, xbin, work, cfg):
        self.xbin = xbin
        self.work = os.path.abspath(work)
        self.cfg = cfg
        self.project_root = PROJECT_ROOT
        os.makedirs(self.work, exist_ok=True)
        self._device = None

    def stage_dir(self, name, create=True):
        idx = STAGES.index(name) + 1 if name in STAGES else 99
        d = os.path.join(self.work, f"{idx:02d}_{name}")
        if create:
            os.makedirs(d, exist_ok=True)
        return d

    @property
    def device(self):
        if self._device is None:
            from .util import get_device
            self._device = get_device(self.cfg.get("device", "auto"))
        return self._device

    def scan(self):
        from .stages.ingest import Scan
        return Scan(self.stage_dir("ingest", create=False))

    def has(self, stage):
        return os.path.exists(os.path.join(self.stage_dir(stage, create=False), ".done"))

    def latest_cloud(self, before):
        """Most recent point cloud produced by a stage that precedes `before`."""
        order = ["upsample", "colorize", "denoise", "filter", "dynamic", "mapbuild"]
        i0 = STAGES.index(before)
        for s in order:
            if STAGES.index(s) < i0 and self.has(s):
                d = os.path.join(self.stage_dir(s, create=False), "cloud")
                if os.path.isdir(d):
                    return d, s
        raise RuntimeError(f"no point cloud available before stage '{before}'")


def _fingerprint(ctx, name):
    sub = {"stage": name, "cfg": ctx.cfg.get(name, {}), "xbin": os.path.abspath(ctx.xbin)}
    return hashlib.sha1(json.dumps(sub, sort_keys=True, default=str).encode()).hexdigest()[:12]


# what each stage reads (a stage is stale when any of these finished after it)
DEPS = {
    "ingest": [], "images": ["ingest"], "slam": ["ingest"], "mapbuild": ["slam"],
    "dynamic": ["mapbuild"], "filter": ["dynamic", "mapbuild"], "denoise": ["filter", "dynamic"],
    "sfm": ["images", "slam"],
    "colorize": ["denoise", "filter", "dynamic", "sfm", "images"], "upsample": ["colorize", "denoise", "filter"],
    "georef": ["slam", "ingest"],
    "export": ["upsample", "colorize", "denoise", "filter", "dynamic", "georef"], "mesh": ["export"], "pano": ["images", "slam"],
}


def _marker(ctx, name):
    return os.path.join(ctx.stage_dir(name, create=False), ".done")


def run_pipeline(ctx, only=None, force=(), until=None):
    enabled = [s for s in STAGES if (only and s in only) or (not only and ctx.cfg["stages"].get(s))]
    if until:
        enabled = [s for s in enabled if STAGES.index(s) <= STAGES.index(until)]
    log(f"work dir {ctx.work}")
    log("stages: " + " -> ".join(enabled))
    report = {}
    for name in enabled:
        d = ctx.stage_dir(name)
        marker = os.path.join(d, ".done")
        fp = _fingerprint(ctx, name)
        fresh = (os.path.exists(marker) and open(marker).read().strip() == fp
                 and name not in force and "all" not in force)
        if fresh:
            mt = os.path.getmtime(marker)
            for dep in DEPS.get(name, []):
                dm = _marker(ctx, dep)
                if os.path.exists(dm) and os.path.getmtime(dm) > mt:
                    fresh = False
        if fresh:
            log(f"== {name}: up to date, skipping")
            report[name] = "cached"
            continue
        if os.path.exists(marker):
            os.remove(marker)
        log(f"== {name}")
        t0 = time.time()
        mod = importlib.import_module(f".stages.{name}", __package__)
        try:
            mod.run(ctx)
        except Exception:
            traceback.print_exc()
            log(f"!! stage {name} failed")
            report[name] = "failed"
            write_json(os.path.join(ctx.work, "report.json"), report)
            raise
        open(marker, "w").write(fp)
        report[name] = f"{time.time() - t0:.1f}s"
        log(f"== {name} done in {time.time() - t0:.1f}s")
    write_json(os.path.join(ctx.work, "report.json"), report)
    return report

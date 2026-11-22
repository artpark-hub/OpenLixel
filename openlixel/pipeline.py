"""Pipeline runner: a dependency-aware scheduler. Stages run as soon as everything they
read is finished, several at a time (separate processes sharing the GPU), with resumable
per-stage output folders. With several GPUs (e.g. `qsub -l ...:ngpus=4`) each running
stage gets its own GPU."""
import hashlib
import importlib
import json
import multiprocessing as mp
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
        # stages whose outputs downstream stages may use: enabled in the config or requested
        self.active = {k for k, v in cfg.get("stages", {}).items() if v}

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
            if s in self.active and STAGES.index(s) < i0 and self.has(s):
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
    "export": ["upsample", "colorize", "denoise", "filter", "dynamic", "georef"],
    "mesh": ["upsample", "colorize", "mapbuild"],
    "splat": ["upsample", "colorize", "sfm", "images", "slam"], "pano": ["images", "slam"],
    "publish": ["export", "mesh", "splat", "pano"],
}


def _marker(ctx, name):
    return os.path.join(ctx.stage_dir(name, create=False), ".done")


# launch order when several stages are ready: longest dependency chain first
PRIORITY = ["ingest", "slam", "images", "mapbuild", "dynamic", "filter", "denoise", "sfm", "colorize",
            "upsample", "georef", "export", "mesh", "splat", "pano", "publish"]


def _is_fresh(ctx, name, force, active):
    marker = _marker(ctx, name)
    if name in force or "all" in force or not os.path.exists(marker):
        return False
    if open(marker).read().strip() != _fingerprint(ctx, name):
        return False
    mt = os.path.getmtime(marker)
    for dep in DEPS.get(name, []):
        dm = _marker(ctx, dep)
        if dep in active and os.path.exists(dm) and os.path.getmtime(dm) > mt:
            return False
    return True


def _run_stage(xbin, work, cfg, active, name):
    """Runs one stage (in a child process when stages run in parallel)."""
    from . import util
    util.set_tag(name)
    ctx = Context(xbin, work, cfg)
    ctx.active = set(active)
    marker = _marker(ctx, name)
    if os.path.exists(marker):
        os.remove(marker)
    ctx.stage_dir(name)
    mod = importlib.import_module(f".stages.{name}", __package__)
    try:
        mod.run(ctx)
    except Exception:
        traceback.print_exc()
        raise
    open(marker, "w").write(_fingerprint(ctx, name))


def _gpu_ids():
    """GPUs this job may use: CUDA_VISIBLE_DEVICES (set by PBS/Slurm), else all GPUs on the node."""
    v = os.environ.get("CUDA_VISIBLE_DEVICES")
    if v is not None:
        return [g.strip() for g in v.split(",") if g.strip() and g.strip() != "-1"]
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20).stdout
        return [str(i) for i, line in enumerate(out.splitlines()) if line.startswith("GPU")]
    except Exception:
        return []


def _child(xbin, work, cfg, active, name, gpu=None):
    if gpu is not None:                     # before anything imports torch / starts a container
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    try:
        _run_stage(xbin, work, cfg, active, name)
    except Exception:
        os._exit(1)


def run_pipeline(ctx, only=None, force=(), until=None):
    enabled = [s for s in STAGES if (only and s in only) or (not only and ctx.cfg["stages"].get(s))]
    if until:
        enabled = [s for s in enabled if STAGES.index(s) <= STAGES.index(until)]
    ctx.active |= set(enabled)
    en = set(enabled)
    par = max(1, int(ctx.cfg.get("parallel", 3)))
    gpus = _gpu_ids() if str(ctx.cfg.get("device", "auto")) != "cpu" else []
    if len(gpus) > 1 and par > 1:
        par = max(par, min(len(gpus), 5))   # one stage per GPU; more than 5 are never ready at once
    load = {g: 0 for g in gpus}
    log(f"work dir {ctx.work}" + (f"  ({len(gpus)} GPUs)" if len(gpus) > 1 else ""))
    log("stages: " + " -> ".join(enabled) + (f"  (up to {par} in parallel)" if par > 1 else ""))
    os.environ["OPENLIXEL_T0"] = str(__import__("openlixel.util", fromlist=["_T0"])._T0)
    spawn = mp.get_context("spawn")
    pending = sorted(enabled, key=PRIORITY.index)
    running, done, failed, report = {}, set(), set(), {}
    t_all = time.time()
    while pending or running:
        for name in list(pending):
            deps = [d for d in DEPS.get(name, []) if d in en]
            if any(d in failed for d in deps):
                pending.remove(name)
                failed.add(name)
                report[name] = "skipped (dependency failed)"
                continue
            if not all(d in done for d in deps):
                continue
            if _is_fresh(ctx, name, force, ctx.active):
                pending.remove(name)
                done.add(name)
                report[name] = "cached"
                log(f"== {name}: up to date, skipping")
                continue
            if len(running) >= par or failed:
                continue
            pending.remove(name)
            log(f"== {name} started")
            if par == 1:
                t0 = time.time()
                try:
                    _run_stage(ctx.xbin, ctx.work, ctx.cfg, ctx.active, name)
                except Exception:
                    log(f"!! stage {name} failed")
                    report[name] = "failed"
                    write_json(os.path.join(ctx.work, "report.json"), report)
                    raise
                done.add(name)
                report[name] = f"{time.time() - t0:.1f}s"
                log(f"== {name} done in {time.time() - t0:.1f}s")
            else:
                gpu = min(load, key=load.get) if len(load) > 1 else None
                if gpu is not None:
                    load[gpu] += 1
                    log(f"   {name} -> GPU {gpu}")
                p = spawn.Process(target=_child, args=(ctx.xbin, ctx.work, ctx.cfg, sorted(ctx.active), name, gpu))
                p.start()
                running[name] = (p, time.time(), gpu)
        for name, (p, t0, gpu) in list(running.items()):
            if p.is_alive():
                continue
            p.join()
            del running[name]
            if gpu is not None:
                load[gpu] -= 1
            if p.exitcode == 0:
                done.add(name)
                report[name] = f"{time.time() - t0:.1f}s"
                log(f"== {name} done in {time.time() - t0:.1f}s")
            else:
                failed.add(name)
                report[name] = "failed"
                log(f"!! stage {name} failed (exit {p.exitcode})")
        if running:
            time.sleep(0.5)
        elif failed and pending:
            for n in pending:
                report[n] = "skipped (earlier stage failed)"
            pending = []
        elif pending and not any(all(d in done for d in DEPS.get(n, []) if d in en) for n in pending) and not failed:
            raise RuntimeError(f"unsatisfiable stage dependencies: {pending}")
    report["_wall_clock"] = f"{time.time() - t_all:.1f}s"
    write_json(os.path.join(ctx.work, "report.json"), report)
    log(f"pipeline finished in {time.time() - t_all:.1f}s")
    bad = [k for k, v in report.items() if v == "failed"]
    if not bad and ctx.has("export"):
        try:
            from .report import write as write_report
            write_report(ctx, report)
        except Exception as e:                       # a report problem must not fail a finished run
            log(f"report not written: {e.__class__.__name__}: {e}")
    if bad:
        raise RuntimeError(f"stages failed: {', '.join(bad)}")
    return report

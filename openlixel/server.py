"""`openlixel serve`: the published web viewer plus a small API, so a viewer opened from the
cluster can compute on the full-resolution data and send edits back to the cluster.

  GET  /api/info              what this server allows, current edits, last job
  POST /api/volume            {"polygon": [[x,y,z],...]} -> fill/cut volume (read-only, always on)
  POST /api/edits             {"edits": [...]} -> WORK/edits.json            (--edit only)
  POST /api/apply             apply edits.json on the cluster (qsub GPU job, else locally) (--edit only)
  GET  /api/status            state of the last apply job

A copy of output/web hosted anywhere else stays a plain read-only viewer."""
import functools
import http.server
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPS = {"delete", "keep", "classify"}
LAYERS = {"points", "splat", "mesh"}


def locate(path):
    """-> (web dir, work dir) from WORK, WORK/output or WORK/output/web."""
    p = os.path.abspath(path)
    for web, work in ((os.path.join(p, "output", "web"), p), (os.path.join(p, "web"), os.path.dirname(p)),
                      (p, os.path.dirname(os.path.dirname(p)))):
        if os.path.exists(os.path.join(web, "index.html")):
            return web, work
    raise SystemExit(f"no published viewer under {path} (run `openlixel publish WORK` first)")


def validate_edits(obj):
    edits = obj.get("edits")
    if not isinstance(edits, list) or len(edits) > 500:
        raise ValueError("edits must be a list (at most 500)")
    out = []
    for e in edits:
        if e.get("op") not in OPS:
            raise ValueError(f"unknown op {e.get('op')!r}")
        layers = [l for l in e.get("layers", sorted(LAYERS)) if l in LAYERS]
        item = {"op": e["op"], "layers": layers}
        if "polygon" in e:
            poly = e["polygon"]
            if not (isinstance(poly, list) and 3 <= len(poly) <= 1000 and all(isinstance(c, list) and len(c) >= 2 for c in poly)):
                raise ValueError("polygon must be 3..1000 [x,y] corners")
            item["polygon"] = [[float(c[0]), float(c[1])] for c in poly]
            zr = e.get("zrange")
            if zr is not None:
                item["zrange"] = [float(zr[0]), float(zr[1])]
        else:
            box = e.get("box")
            if not (isinstance(box, list) and len(box) == 2 and all(isinstance(c, list) and len(c) == 3 for c in box)):
                raise ValueError("box must be [[x0,y0,z0],[x1,y1,z1]]")
            item["box"] = [[float(v) for v in c] for c in box]
        if e["op"] == "classify":
            item["class"] = int(e.get("class", 1))
            if not 0 <= item["class"] <= 255:
                raise ValueError("class must be 0..255")
        out.append(item)
    return {"edits": out}


class State:
    def __init__(self, work, allow_edit, use_pbs):
        self.work, self.allow_edit, self.use_pbs = work, allow_edit, use_pbs
        self.job, self.proc, self.lock = None, None, threading.Lock()

    def job_status(self):
        if self.job is None:
            return {"state": "none"}
        if self.job.startswith("local:"):
            rc = self.proc.poll()
            st = "running" if rc is None else ("done" if rc == 0 else "failed")
        else:
            r = subprocess.run(["qstat", "-x", "-f", self.job], capture_output=True, text=True)
            kv = dict(l.strip().split(" = ", 1) for l in r.stdout.splitlines() if " = " in l)
            st = {"Q": "queued", "R": "running", "E": "running", "H": "queued"}.get(kv.get("job_state"), None)
            if st is None or "Exit_status" in kv:          # finished (E = exiting, output being copied)
                st = "done" if kv.get("Exit_status", "1") == "0" else "failed"
        log = os.path.join(self.work, "edit.log")
        tail = open(log).read().splitlines()[-3:] if os.path.exists(log) else []
        return {"state": st, "job": self.job, "log": tail}

    def apply(self):
        with self.lock:
            if self.job and self.job_status()["state"] in ("queued", "running"):
                return {"job": self.job, "state": "already running"}
            if self.use_pbs:
                r = subprocess.run(["qsub", "-j", "oe", "-o", os.path.join(self.work, "edit.pbs.log"), "-v", f"WORK={self.work}",
                                    os.path.join(ROOT, "jobs", "openlixel_edit.pbs")],
                                   capture_output=True, text=True, cwd=ROOT)
                if r.returncode != 0:
                    raise RuntimeError(r.stderr.strip() or "qsub failed")
                self.job = r.stdout.strip()
            else:
                self.proc = subprocess.Popen([sys.executable, "-m", "openlixel", "edit", self.work],
                                             stdout=open(os.path.join(self.work, "edit.log"), "w"),
                                             stderr=subprocess.STDOUT, cwd=ROOT)
                self.job = f"local:{self.proc.pid}"
            return {"job": self.job, "state": "submitted"}


class Handler(http.server.SimpleHTTPRequestHandler):
    state = None

    def log_message(self, *a):
        pass

    def end_headers(self):
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")      # revalidate: tiles change after edits
        super().end_headers()

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        if n > 2_000_000:
            raise ValueError("request too large")
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        S = self.state
        if self.path.startswith("/api/info"):
            ep = os.path.join(S.work, "edits.json")
            return self._json({"edit": S.allow_edit, "volume": True, "pbs": S.use_pbs,
                               "edits": json.load(open(ep))["edits"] if os.path.exists(ep) else [],
                               "job": S.job_status()})
        if self.path.startswith("/api/status"):
            return self._json(S.job_status())
        return super().do_GET()

    def do_POST(self):
        S = self.state
        try:
            if self.path.startswith("/api/volume"):
                from .edit import volume
                body = self._body()
                poly = body.get("polygon")
                if not (isinstance(poly, list) and 3 <= len(poly) <= 1000):
                    raise ValueError("polygon needs 3..1000 corners")
                zr = body.get("zrange")
                zr = [float(zr[0]), float(zr[1])] if isinstance(zr, list) and len(zr) == 2 else None
                return self._json(volume(S.work, [[float(v) for v in c[:3]] for c in poly], zrange=zr))
            if not S.allow_edit:
                return self._json({"error": "editing is disabled (start with `openlixel serve --edit`)"}, 403)
            if self.path.startswith("/api/edits"):
                e = validate_edits(self._body())
                with open(os.path.join(S.work, "edits.json"), "w") as fh:
                    json.dump(e, fh, indent=1)
                return self._json({"saved": len(e["edits"])})
            if self.path.startswith("/api/apply"):
                return self._json(S.apply())
            return self._json({"error": "unknown endpoint"}, 404)
        except (ValueError, KeyError, TypeError) as ex:
            return self._json({"error": str(ex)}, 400)
        except Exception as ex:                                  # report, keep serving
            return self._json({"error": f"{ex.__class__.__name__}: {ex}"}, 500)


def serve(path, host="127.0.0.1", port=8000, allow_edit=False, pbs="auto"):
    web, work = locate(path)
    mimetypes.add_type("text/javascript", ".js")
    for ext in (".spz", ".pnts", ".glb"):
        mimetypes.add_type("application/octet-stream", ext)
    use_pbs = shutil.which("qsub") is not None if pbs == "auto" else pbs == "yes"
    Handler.state = State(work, allow_edit, use_pbs)
    srv = http.server.ThreadingHTTPServer((host, port), functools.partial(Handler, directory=web))
    mode = ("editing on, applied by " + ("PBS GPU jobs" if use_pbs else "this machine")) if allow_edit else "view + volume"
    print(f"serving {web} at http://{host}:{port}/  ({mode}; Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass

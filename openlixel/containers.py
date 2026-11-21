"""Run tools that ship as containers (GLIM, COLMAP) with apptainer/singularity."""
import os
import shutil
import subprocess

from .util import log

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def apptainer():
    for p in [os.environ.get("OPENLIXEL_APPTAINER", ""), "apptainer", "singularity"]:
        if p and shutil.which(p):
            return shutil.which(p)
    raise RuntimeError("apptainer/singularity not found (set OPENLIXEL_APPTAINER)")


def find_image(name, override=""):
    """containers/<name>_sb (unpacked sandbox, fast start) or containers/<name>.sif."""
    if override:
        return override
    for cand in (f"containers/{name}_sb", f"containers/{name}.sif"):
        p = os.path.join(PROJECT_ROOT, cand)
        if os.path.exists(p):
            return p
    raise RuntimeError(f"container '{name}' not found in {PROJECT_ROOT}/containers "
                       "(run setup/build_containers.sh)")


def run(image, shell_cmd, binds, log_path, gpu=False, env=None, home=None):
    """home: host directory used as $HOME inside the container."""
    env = dict(env or {})
    env.pop("HOME", None)
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    cmd = [apptainer(), "exec", "--contain", "--cleanenv"]
    if home:
        os.makedirs(home, exist_ok=True)
        cmd += ["--home", f"{home}:/home/openlixel"]
    if gpu:
        cmd.append("--nv")
    for src, dst in binds.items():
        cmd += ["-B", f"{src}:{dst}"]
    if env:
        cmd += ["--env", ",".join(f"{k}={v}" for k, v in env.items())]
    cmd += [image, "bash", "-c", shell_cmd]
    with open(log_path, "a") as lf:
        lf.write("$ " + shell_cmd + "\n")
        lf.flush()
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    if p.returncode != 0:
        tail = open(log_path, errors="replace").read()[-2500:]
        raise RuntimeError(f"container command failed (exit {p.returncode}): {shell_cmd[:200]}\n{tail}")
    return p.returncode

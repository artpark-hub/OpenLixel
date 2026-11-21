#!/bin/bash
# One-time setup on a Linux machine with internet access (the login node here).
#   - Python 3.12 env (conda for the interpreter, venv for packages)
#   - GLIM + COLMAP containers (pulled from Docker Hub, unpacked to sandboxes)
#   - segmentation weights
# Compute nodes only need read access to the resulting folder.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# OpenSSL 3.5 sends post-quantum key shares that this network drops -> classic groups only
export OPENSSL_CONF="$ROOT/setup/openssl-classic.cnf"
CONDA=${CONDA:-$HOME/miniconda3/bin/conda}

if [ ! -x env/bin/python ]; then
  "$CONDA" create -y -q -p "$ROOT/conda" python=3.12
  "$ROOT/conda/bin/python" -m venv env
fi
P="env/bin/pip install --timeout 60 --retries 10"
$P -U pip
$P torch torchvision --index-url https://download.pytorch.org/whl/cu126
$P -r setup/requirements.txt
# ultralytics drags in the GUI OpenCV build (needs X11 libs) -> keep the headless one
env/bin/pip uninstall -y opencv-python >/dev/null 2>&1 || true
$P --force-reinstall --no-deps opencv-python-headless

bash setup/build_containers.sh
bash setup/download_models.sh
echo "setup complete"

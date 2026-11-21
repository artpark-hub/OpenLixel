#!/bin/bash
# Pull the GLIM (CUDA 12.5, ROS 2 Jazzy) and COLMAP (CUDA) images and unpack them into
# sandbox directories, which start instantly where squashfuse is unavailable.
# CUDA 12.5 images need an NVIDIA driver >= 555 (this cluster: 570).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/setup/site.env" ] && . "$ROOT/setup/site.env"
A=${OPENLIXEL_APPTAINER:-$(command -v apptainer || command -v singularity)}
export APPTAINER_CACHEDIR="$ROOT/.cache" APPTAINER_TMPDIR="$ROOT/.tmp"
mkdir -p "$ROOT/containers" "$APPTAINER_TMPDIR"
cd "$ROOT/containers"
GLIM_IMAGE=${GLIM_IMAGE:-docker://koide3/glim_ros2:jazzy_cuda12.5}
COLMAP_IMAGE=${COLMAP_IMAGE:-docker://colmap/colmap:20261109.9263}
[ -e glim.sif ]   || "$A" pull glim.sif "$GLIM_IMAGE"
[ -e colmap.sif ] || "$A" pull colmap.sif "$COLMAP_IMAGE"
[ -d glim_sb ]    || "$A" build --sandbox glim_sb glim.sif
[ -d colmap_sb ]  || "$A" build --sandbox colmap_sb colmap.sif
echo "containers ready: $(ls -d "$ROOT"/containers/*_sb | tr '\n' ' ')"

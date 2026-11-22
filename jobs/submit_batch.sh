#!/usr/bin/env bash
# Submit one pipeline job per scan; PBS spreads them over the free GPUs of all nodes.
#   jobs/submit_batch.sh OUT_ROOT scan1.xbin [scan2.xbin ...] [-- --extras --splat]
#   env: GPUS (per job, default 4), NCPUS (default 48), MEM (default 480gb)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT_ROOT=${1:?usage: submit_batch.sh OUT_ROOT scan.xbin ... [-- ARGS]}; shift
SCANS=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do SCANS+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
ARGS="$*"
for x in "${SCANS[@]}"; do
  name=$(basename "$(dirname "$x")"); [ "$name" = "." ] && name=$(basename "$x" .xbin)
  # qsub -v splits on commas: stage lists in ARGS must use '+'
  id=$(qsub -N "ol_${name:0:11}" -l "select=1:ncpus=${NCPUS:-48}:ngpus=${GPUS:-4}:mem=${MEM:-480gb}" \
       -v "XBIN=$x,OUT=$OUT_ROOT/$name,ARGS=$ARGS" jobs/openlixel.pbs)
  echo "$id  $name -> $OUT_ROOT/$name"
done

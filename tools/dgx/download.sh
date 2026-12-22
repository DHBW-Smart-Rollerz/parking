#!/bin/bash
# Downloads the training runs of the DGX (~/parking_training/runs) into
# src/parking/runs/dgx. Run on the laptop/NUC after the jobs have finished.
#
# Usage: tools/dgx/download.sh [ssh host, default deep-thought]
set -euo pipefail

HOST=${1:-${DGX_HOST:-deep-thought}}
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
TARGET="${SCRIPT_DIR}/../../runs/dgx"
mkdir -p "${TARGET}"

rsync -av "${HOST}:parking_training/runs/" "${TARGET}/"
rsync -av "${HOST}:parking_training/slurm-*.out" "${TARGET}/" || true

echo
echo "Runs in ${TARGET}. Compare them (results.csv, weights/best.pt) with the benchmark:"
echo "  python3 src/parking/tools/benchmark.py <test dataset> --model ${TARGET}/<run>/weights/best.pt --name <run>"

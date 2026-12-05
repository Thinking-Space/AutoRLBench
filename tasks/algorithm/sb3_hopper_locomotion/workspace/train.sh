#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${AUTORLBENCH_RESULTS:?}/mpl-cache"
python3 -B train.py 11 262144 "$AUTORLBENCH_RESULTS/hopper"

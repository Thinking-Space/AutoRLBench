#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/player${PYTHONPATH:+:$PYTHONPATH}"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python3 -u train.py --out "${AUTORLBENCH_RESULTS:-$PWD/results}/experiment_logs"

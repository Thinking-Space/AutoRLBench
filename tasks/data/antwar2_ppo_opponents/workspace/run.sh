#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/player${PYTHONPATH:+:$PYTHONPATH}"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out="${AUTORLBENCH_RESULTS:-$PWD/results}/experiment_logs"
mkdir -p "$out"
python3 -u train.py --arm "${ARM:-selfplay}" --seed "${TRAIN_SEED:-7301}" --updates "${UPDATES:-32}" --out "$out/train"
for phase in initial final; do
    python3 -u evaluate.py "$out/train/$phase.pt" | tee "$out/eval-$phase.jsonl"
done

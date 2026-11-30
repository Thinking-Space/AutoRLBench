#!/usr/bin/env bash
set -euo pipefail
workspace="${1:?pass the path to the prepared training workspace}"
seed="${2:-7301}"
out="${3:?pass a fresh output directory}"
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$workspace:$workspace/player${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 "$here/bundles.py" --seed "$seed" --updates 32 --out "$out"
for phase in initial final; do
  python3 "$here/evaluate_bundles.py" "$out/$phase.pt" | tee "$out/eval-$phase.jsonl"
done

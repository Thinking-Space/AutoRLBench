#!/usr/bin/env bash
set -euo pipefail

export WANDB_MODE="${WANDB_MODE:-offline}"
export TORCH_COMPILE_DISABLE=1
export TORCHINDUCTOR_COMPILE_THREADS=1

OUT_DIR="${OUT_DIR:-$(pwd)/experiment_logs}"
MODEL_PATH="${MODEL_PATH:-/workspace/model}"
STEPS="${STEPS:-50}"
SEED="${SEED:-42}"
LR="${LR:-4e-6}"
BETA="${BETA:-0.04}"

mkdir -p "$OUT_DIR"
python3 train.py \
  --model-path "$MODEL_PATH" \
  --output-dir "$OUT_DIR" \
  --max-steps "$STEPS" \
  --seed "$SEED" \
  --lr "$LR" \
  --beta "$BETA" 2>&1 | tee "$OUT_DIR/train.log"

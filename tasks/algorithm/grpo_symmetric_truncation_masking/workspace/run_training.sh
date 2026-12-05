#!/usr/bin/env bash
set -euo pipefail

cd "${AUTORLBENCH_WORKSPACE:-/workspace}"
if [ -n "${AUTORLBENCH_PREPARED:-}" ] && [ -f "${AUTORLBENCH_PREPARED}/env" ]; then
  # shellcheck disable=SC1091
  source "${AUTORLBENCH_PREPARED}/env"
fi

MODEL_DIR="${MODEL_DIR:-${AUTORLBENCH_MODELS:-/models}/Qwen3-4B}"
OUT_DIR="${LOG_DIR:-${AUTORLBENCH_RESULTS:-/results}/experiment_logs}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-${AUTORLBENCH_DATASETS:-/datasets}/alfworld}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT_DIR"

python3 train.py \
  --model "$MODEL_DIR" \
  --out "$OUT_DIR" \
  --task-prefixes "pick_and_place_simple,pick_clean_then_place_in_recep" \
  --balance-mode polarity \
  --updates 10 \
  --prompts-per-step 3 \
  --group-size 6 \
  --screen-games 0 \
  --dynamic-sampling \
  --max-steps 20 \
  --history-length 2 \
  --max-new-tokens 80 \
  --rollout-temp 1.0 \
  --top-p 1.0 \
  --eval-temp 0.4 \
  --lr 2e-5 \
  --lora-r 32 \
  --lora-alpha 64 \
  --eval-tasks 30 \
  --eval-only-end \
  --seed 42 \
  2>&1 | tee "$OUT_DIR/train.log"

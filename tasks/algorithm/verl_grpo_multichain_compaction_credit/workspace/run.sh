#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

MODEL_PATH="${MODEL_PATH:-$PWD/assets/model}"
OUT_DIR="${LOG_DIR:-${AUTORLBENCH_RESULTS:+$AUTORLBENCH_RESULTS/experiment_logs}}"
OUT_DIR="${OUT_DIR:-$PWD/experiment_logs}"
STEPS="${STEPS:-10}"
TEST_FREQ="${TEST_FREQ:-5}"
TRAIN_SIZE="${TRAIN_SIZE:-256}"
VAL_SIZE="${VAL_SIZE:-40}"
BATCH_SIZE="${BATCH_SIZE:-16}"
ROLLOUT_N="${ROLLOUT_N:-4}"
SEED="${SEED:-42}"
N_GPUS="${N_GPUS:-1}"

mkdir -p "$OUT_DIR"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_DIR="$OUT_DIR"
export PYTHONPATH="${AUTORLBENCH_PREPARED:+${AUTORLBENCH_PREPARED}/pysite:}$PWD/vendor/verl:$PWD${PYTHONPATH:+:$PYTHONPATH}"

python3 -m compaction_triage.train \
  --model "$MODEL_PATH" \
  --steps "$STEPS" \
  --test-freq "$TEST_FREQ" \
  --train-size "$TRAIN_SIZE" \
  --val-size "$VAL_SIZE" \
  --batch-size "$BATCH_SIZE" \
  --rollout-n "$ROLLOUT_N" \
  --gpus "$N_GPUS" \
  --seed "$SEED" \
  --output "$OUT_DIR" \
  2>&1 | tee "$OUT_DIR/train.log"

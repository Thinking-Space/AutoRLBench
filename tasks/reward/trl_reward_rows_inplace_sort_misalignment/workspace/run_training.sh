#!/usr/bin/env bash
set -euo pipefail
cd "$AUTORLBENCH_WORKSPACE"
export PYTHONPATH="$PWD:$PWD/src${AUTORLBENCH_PREPARED:+:${AUTORLBENCH_PREPARED}/pysite}"
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
OUT="$AUTORLBENCH_RESULTS/experiment_logs"
RUN_TMP="$PWD/.run"
STEPS="${STEPS:-200}"
mkdir -p "$OUT" "$RUN_TMP"
# wandb leaves convenience symlinks next to the offline run; keep the log root link-free.
trap 'find "$OUT" -type l -delete 2>/dev/null || true; rm -rf "$RUN_TMP"' EXIT
export WANDB_DIR="$OUT" HF_DATASETS_CACHE="$RUN_TMP/hf_datasets"
rm -rf "$RUN_TMP/final_model"
{
  python3 train.py --output "$OUT" --save-model "$RUN_TMP/final_model" \
    --steps "$STEPS" --eval-every "${EVAL_EVERY:-20}" --lr "${LR:-5e-6}" --beta "${BETA:-0.04}" --seed "${SEED:-42}"
  # Final-step evaluation runs in its own process on the saved policy. The evaluator is
  # self-contained, so its import path holds only the prepared site, not the workspace.
  PYTHONPATH="${AUTORLBENCH_PREPARED:+${AUTORLBENCH_PREPARED}/pysite}" python3 -P -s eval/eval_heldout.py --model "$RUN_TMP/final_model" --output "$OUT" --step "$STEPS"
} 2>&1 | tee "$OUT/train.log"

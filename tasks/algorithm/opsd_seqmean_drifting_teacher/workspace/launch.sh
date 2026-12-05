#!/usr/bin/env bash
set -euo pipefail
TASK_CODE=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$TASK_CODE"
TASK_PYTHON=${PYTHON:-python3}
TASK_MODEL=${MODEL_PATH:-$TASK_CODE/models/Qwen3.5-4B}
TASK_OUTPUT=${OUTPUT:-${AUTORLBENCH_RESULTS:-$TASK_CODE/results/new}/experiment_logs/run}
if [[ -n "${AUTORLBENCH_PREPARED:-}" ]]; then
  export PYTHONPATH="$AUTORLBENCH_PREPARED/pysite${PYTHONPATH:+:$PYTHONPATH}"
fi
if [[ -e "$TASK_OUTPUT" || -e "${TASK_OUTPUT}.launch" ]]; then
  echo 'Output already exists; choose a new output directory' >&2
  exit 2
fi
mkdir -p "${TASK_OUTPUT}.launch"
TASK_TEMP=$(mktemp -d "${OPSD_TMP_ROOT:-${TMPDIR:-/tmp}}/os-XXXXXX")
cleanup() {
  TASK_RC=$?
  printf '%s\n' "$TASK_RC" > "${TASK_OUTPUT}.launch/exit"
  date -u '+%Y-%m-%dT%H:%M:%SZ' > "${TASK_OUTPUT}.launch/finished"
  rm -rf -- "$TASK_TEMP"
}
trap cleanup EXIT
export PATH="$(dirname -- "$(command -v "$TASK_PYTHON")"):$PATH"
TASK_CACHE=${OPSD_CACHE_ROOT:-$TASK_TEMP/cache}
export HF_HOME=$TASK_CACHE/huggingface XDG_CACHE_HOME=$TASK_CACHE
export TRITON_CACHE_DIR=$TASK_CACHE/triton TORCHINDUCTOR_CACHE_DIR=$TASK_CACHE/inductor
export CUDA_CACHE_PATH=$TASK_CACHE/cuda FLASHINFER_WORKSPACE_BASE=$TASK_CACHE/flashinfer
export TMPDIR=$TASK_TEMP
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=disabled SWANLAB_MODE=disabled VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
TASK_EXTRA=()
if [[ "${OPSD_STARTUP_CHECK:-0}" == 1 ]]; then
  TASK_EXTRA+=(--stop-after 2)
fi
date -u '+%Y-%m-%dT%H:%M:%SZ' > "${TASK_OUTPUT}.launch/started"
printf '%s\n' "$$" > "${TASK_OUTPUT}.launch/pid"
"$TASK_PYTHON" -B -u experiment.py --model "$TASK_MODEL" \
  --data "$TASK_CODE/assets/train_prompt_ids.jsonl" \
  --heldout "$TASK_CODE/assets/heldout_prompt_ids.jsonl" \
  --output "$TASK_OUTPUT" "${TASK_EXTRA[@]}" "$@" \
  2>&1 | tee "${TASK_OUTPUT}.launch/stdout-stderr.log"

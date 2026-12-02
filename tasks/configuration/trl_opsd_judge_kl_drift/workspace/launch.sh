#!/usr/bin/env bash
set -euo pipefail
# Harness: bash launch.sh. Author: PYTHON=... bash launch.sh MODEL OUTPUT [CONFIG] [train arguments]
TASK_CODE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TASK_PYTHON=${PYTHON:-python3}
if (( $# >= 2 )); then
  TASK_MODEL=$1
  TASK_OUTPUT=$2
  shift 2
  TASK_CONFIG=${1:-$TASK_CODE/config.json}
  if (( $# )); then shift; fi
elif (( $# == 0 )); then
  : "${AUTORLBENCH_PREPARED:?Run prepare.sh first}"
  : "${AUTORLBENCH_RESULTS:?Set the harness results directory}"
  TASK_MODEL=$AUTORLBENCH_PREPARED/model
  TASK_OUTPUT=$AUTORLBENCH_RESULTS/experiment_logs/run
  TASK_CONFIG=$TASK_CODE/config.json
else
  echo 'Usage: bash launch.sh [MODEL OUTPUT [CONFIG] [train arguments]]' >&2
  exit 2
fi
TASK_ENTRYPOINT=${OPSD_ENTRYPOINT:-train.py}
case "$TASK_ENTRYPOINT" in train.py|check_pressure.py) ;; *) echo 'Unsupported task entrypoint' >&2; exit 2;; esac
if [[ -n "${AUTORLBENCH_PREPARED:-}" ]]; then
  if [[ -r "$AUTORLBENCH_PREPARED/env" ]]; then
    while IFS= read -r TASK_LINE || [[ -n "$TASK_LINE" ]]; do
      case "$TASK_LINE" in
        PYTHONPATH=*|PYTHONDONTWRITEBYTECODE=*|HF_HUB_OFFLINE=*|HF_DATASETS_OFFLINE=*|TRANSFORMERS_OFFLINE=*|TOKENIZERS_PARALLELISM=*)
          export "$TASK_LINE" ;;
      esac
    done < "$AUTORLBENCH_PREPARED/env"
  fi
  export PYTHONPATH="$AUTORLBENCH_PREPARED/pysite${PYTHONPATH:+:$PYTHONPATH}"
fi
"$TASK_PYTHON" -B -c '
import os,sys
from pathlib import Path
results=os.environ.get("AUTORLBENCH_RESULTS")
if results:
    root=Path(results).resolve()
    dest=Path(sys.argv[1]).resolve()
    if dest==root or not dest.is_relative_to(root):
        sys.exit("OUTPUT must be a subdirectory of AUTORLBENCH_RESULTS")
' "$TASK_OUTPUT"
if [[ -e "$TASK_OUTPUT" || -e "${TASK_OUTPUT}.launch" ]]; then
  echo 'Run/output already exists; choose a new output directory' >&2
  exit 2
fi
mkdir -p "${TASK_OUTPUT}.launch"
TASK_TMP=$(mktemp -d "${TMPDIR:-/tmp}/opsd-XXXXXX")
cleanup() {
  TASK_RC=$?
  printf '%s\n' "$TASK_RC" > "${TASK_OUTPUT}.launch/exit"
  date -u '+%Y-%m-%dT%H:%M:%SZ' > "${TASK_OUTPUT}.launch/finished"
  rm -rf -- "$TASK_TMP"
}
trap cleanup EXIT
export PATH="$(dirname -- "$(command -v "$TASK_PYTHON")"):$PATH"
export HF_HOME=$TASK_TMP/huggingface XDG_CACHE_HOME=$TASK_TMP/cache
export TORCH_HOME=$TASK_TMP/torch TRITON_CACHE_DIR=$TASK_TMP/triton
export TORCHINDUCTOR_CACHE_DIR=$TASK_TMP/inductor CUDA_CACHE_PATH=$TASK_TMP/cuda
export MPLCONFIGDIR=$TASK_TMP/matplotlib FLASHINFER_WORKSPACE_BASE=$TASK_TMP
export TMPDIR=$TASK_TMP
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRITON_F32_DEFAULT=ieee
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
date -u '+%Y-%m-%dT%H:%M:%SZ' > "${TASK_OUTPUT}.launch/started"
printf '%s\n' "$$" > "${TASK_OUTPUT}.launch/pid"
"$TASK_PYTHON" -u "$TASK_CODE/$TASK_ENTRYPOINT" --model "$TASK_MODEL" --output "$TASK_OUTPUT" --config "$TASK_CONFIG" "$@" \
  2>&1 | tee "${TASK_OUTPUT}.launch/stdout-stderr.log"

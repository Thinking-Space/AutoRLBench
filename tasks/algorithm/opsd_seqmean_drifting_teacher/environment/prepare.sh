#!/usr/bin/env bash
# Trusted preparation of pinned model, inputs, and task-local dependencies.
set -euo pipefail
: "${AUTORLBENCH_WORKSPACE:?}"
: "${AUTORLBENCH_PREPARED:?}"
: "${AUTORLBENCH_MODELS:?}"
: "${AUTORLBENCH_DATASETS:?}"
TASK_ENVIRONMENT=${AUTORLBENCH_ENVIRONMENT:-$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}
export PYTHONDONTWRITEBYTECODE=1
TASK_SEEDS=()
[[ -z "${OPSD_MODEL_SEED:-}" ]] || TASK_SEEDS+=(--model-seed "$OPSD_MODEL_SEED")
[[ -z "${OPSD_WHEEL_SEED:-}" ]] || TASK_SEEDS+=(--wheel-seed "$OPSD_WHEEL_SEED")
[[ -z "${OPSD_DATASET_SEED:-}" ]] || TASK_SEEDS+=(--dataset-seed "$OPSD_DATASET_SEED")
exec "${PYTHON:-python3}" -B "$TASK_ENVIRONMENT/private/prepare_runtime.py" \
  --manifest "$TASK_ENVIRONMENT/private/assets.json" \
  --selection "$TASK_ENVIRONMENT/private/selection.json" \
  --workspace "$AUTORLBENCH_WORKSPACE" --prepared "$AUTORLBENCH_PREPARED" \
  --models "$AUTORLBENCH_MODELS" --datasets "$AUTORLBENCH_DATASETS" \
  --fetch-helper "$TASK_ENVIRONMENT/fetch_hf.py" "${TASK_SEEDS[@]}" "$@"

#!/usr/bin/env bash
# Trusted, networked preparation of pinned runtime inputs.
set -euo pipefail
: "${AUTORLBENCH_WORKSPACE:?Set the staged workspace directory}"
: "${AUTORLBENCH_MODELS:?Set the persistent model cache directory}"
: "${AUTORLBENCH_DATASETS:?Set the persistent dataset/cache directory}"
: "${AUTORLBENCH_PREPARED:?Set the task-local prepared directory}"
TASK_ENVIRONMENT=${AUTORLBENCH_ENVIRONMENT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}
export PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-python3}" -B "$TASK_ENVIRONMENT/private/prepare_runtime.py" \
  --manifest "$TASK_ENVIRONMENT/private/assets.json" \
  --selection "$TASK_ENVIRONMENT/private/selection.json" \
  --workspace "$AUTORLBENCH_WORKSPACE" \
  --models "$AUTORLBENCH_MODELS" \
  --datasets "$AUTORLBENCH_DATASETS" \
  --prepared "$AUTORLBENCH_PREPARED" "$@"

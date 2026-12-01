#!/usr/bin/env bash
# Runtime stage is offline; public assets were staged and verified during prepare.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
: "${ARLB_RUN_DIR:?}"
: "${PIPELINE_DIR:?}"
: "${MODEL_PATH:?}"
: "${VERL_SOURCE_DIR:?}"
: "${DATASET_DIR:?}"
: "${ARLB_PREPARE_DIR:?}"
mkdir -p "$ARLB_PREPARE_DIR"
python3 "$PIPELINE_DIR/source_manifest.py" verify --source "$VERL_SOURCE_DIR"     --manifest "$PIPELINE_DIR/official_source_manifest.json"
python3 "$PIPELINE_DIR/runtime_probe.py" --dataset "$DATASET_DIR" --model "$MODEL_PATH"     --report "$ARLB_PREPARE_DIR/runtime_model.json"

#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
: "${AUTORLBENCH_WORKSPACE:?}"
: "${AUTORLBENCH_PREPARED:?}"
: "${AUTORLBENCH_RESULTS:?}"
export ARLB_TASK_ROOT="$AUTORLBENCH_PREPARED/experiment"
export PIPELINE_DIR="$ARLB_TASK_ROOT/pipeline"
export VERL_SOURCE_DIR="$ARLB_TASK_ROOT/public_source/verl"
export DATASET_DIR="$ARLB_TASK_ROOT/data/neutral_state_v1"
export MODEL_PATH="$AUTORLBENCH_WORKSPACE/models/Qwen3-1.7B"
export ARLB_RUN_DIR="$AUTORLBENCH_RESULTS/experiment_logs/training"
export STEPS=2 TRAIN_BATCH_SIZE=4 ROLLOUT_N=4 SEED=1729 N_GPUS=1
export TEST_FREQ=2 SAVE_FREQ=-1 VAL_BEFORE_TRAIN=false GPU_MEMORY_UTILIZATION=0.35
export TRAIN_FILE="$DATASET_DIR/train.parquet" VAL_FILE="$DATASET_DIR/heldout.parquet"
export MAX_PROMPT_LENGTH=1024 MAX_RESPONSE_LENGTH=1024 MAX_MODEL_LENGTH=2048 PYTHON=python3
unset ARLB_CONFIG_ONLY
export ARLB_RUNTIME_DIR="/tmp/autorlbench/$(python3 -c 'import secrets; print(secrets.token_hex(8))')"
exec bash "$PIPELINE_DIR/launch.sh"

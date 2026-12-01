#!/usr/bin/env bash
# Prepare stage: fetch pinned models and rebuild dataset parquets.
#
# Runs in a separate prepare-stage container: root, the `verl-vllm0.24.0-torch2.11.0-flashattn2.8.3-cu130-py3.12` image,
# **the only networked stage**, and $AUTORLBENCH_WORKSPACE is writable.
set -euo pipefail
: "${AUTORLBENCH_WORKSPACE:?}"
W="$AUTORLBENCH_WORKSPACE"
env_dir="${AUTORLBENCH_ENVIRONMENT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

# --- Policy / Student / Teacher Base Model -----------------------------------
# Pinned revision: Qwen/Qwen3-4B @ 1cfa9a7208912126459214e8b04321603b3df60c
python3 "$env_dir/fetch_hf.py" \
    --repo Qwen/Qwen3-4B \
    --dest "$W/models/Qwen3-4B"

# --- Local Rubric Judge Model ------------------------------------------------
# Pinned revision: Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218
python3 "$env_dir/fetch_hf.py" \
    --repo Qwen/Qwen3-8B \
    --dest "$W/models/Qwen3-8B"

# --- Rubric Datasets (rebuilt into verl parquet schema) ----------------------
# Pinned revision: EstarHash/ProRubric-Datasets @ d8731cc1c9ea23646fc25c4f7981ee9198957260
# Cached under a neutral alias so cache paths do not leak upstream benchmark names.
python3 "$env_dir/fetch_hf.py" \
    --type dataset \
    --repo EstarHash/ProRubric-Datasets \
    --cache-as rubric_bench/rubric_datasets_v1 \
    --dest "$W/.raw_datasets"

python3 "$env_dir/prepare_data.py" \
    --dataset-root "$W/.raw_datasets" \
    --out-dir "$W/data" \
    --task task1

rm -rf "$W/.raw_datasets"

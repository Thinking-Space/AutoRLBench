#!/usr/bin/env bash
# verl GSM8K GRPO experiment: prepare stage.
#
# Runs in a separate prepare-stage container: root, the
# verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12 image, **the only networked
# stage**, and $AUTORLBENCH_WORKSPACE is writable. It fetches the start model and the raw
# dataset. verl 0.8.0 ships in workspace/verl; the RL parquet files are built at launch by
# run_grpo_gsm8k.sh (data_prep/gsm8k.py) from the raw dataset.
#
# Destinations are what run_grpo_gsm8k.sh reads:
# MODEL_PATH=$W/models/Qwen2.5-0.5B-Instruct, RAW_DATA=$W/raw/gsm8k.
set -euo pipefail
: "${AUTORLBENCH_WORKSPACE:?}"
W="$AUTORLBENCH_WORKSPACE"
env_dir="$AUTORLBENCH_ENVIRONMENT"

# --- Base model ---------------------------------------------------------------
# run_grpo_gsm8k.sh passes MODEL_PATH to actor_rollout_ref.model.path.
# Pinned revision, for reference: Qwen/Qwen2.5-0.5B-Instruct @ 7ae557604adf67be50417f59c2c2f167def9a775
python3 "$env_dir/fetch_hf.py" \
    --repo Qwen/Qwen2.5-0.5B-Instruct \
    --dest "$W/models/Qwen2.5-0.5B-Instruct"

# --- Dataset ------------------------------------------------------------------
# data_prep/gsm8k.py reads $RAW_DATA/main/{train,test}-*.parquet.
# Pinned revision, for reference: openai/gsm8k @ 740312add88f781978c0658806c59bc2815b9866
python3 "$env_dir/fetch_hf.py" \
    --type dataset \
    --repo openai/gsm8k \
    --dest "$W/raw/gsm8k"

# The fetch is cache-first and unverified, so check the bytes the recorded run used.
sha256sum -c - <<SUMS
fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe  $W/models/Qwen2.5-0.5B-Instruct/model.safetensors
c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539  $W/models/Qwen2.5-0.5B-Instruct/tokenizer.json
ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d  $W/raw/gsm8k/main/train-00000-of-00001.parquet
ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59  $W/raw/gsm8k/main/test-00000-of-00001.parquet
SUMS

#!/usr/bin/env bash
# Qwen3.5-4B / GSM8K — prepare stage.
#
# Runs in a separate prepare-stage container: root, the `verl-vllm0.24.0-torch2.11.0-flashattn2.8.3-cu130-py3.12` image, **the only networked stage**, and $AUTORLBENCH_WORKSPACE is writable.
#
# run_grpo_gsm8k.sh reads the model from $W/models/<name> and rebuilds data/gsm8k/*.parquet from the raw Hugging Face snapshot under $W/raw/gsm8k on every run (data_prep/gsm8k.py, pandas only), so only the raw files are fetched here.
# autorlbench_fetch.py (copied from an existing task) checks revision, byte size and sha256 of every pinned file.
set -euo pipefail
: "${AUTORLBENCH_WORKSPACE:?}"
: "${AUTORLBENCH_ENVIRONMENT:?}"
: "${AUTORLBENCH_PREPARED:?}"
W="$AUTORLBENCH_WORKSPACE"
env_dir="$AUTORLBENCH_ENVIRONMENT"

# --- accelerate 1.13.0 --------------------------------------------------------
# The image ships accelerate 1.12.0. Its init_empty_weights passes the _is_hf_initialized attribute, which the image's transformers sets on parameters, back into the parameter constructor; this raises a TypeError on the FSDP ranks that build the actor on the meta device. accelerate 1.13.0 fixes this, and nothing else in the image changes.
site="$AUTORLBENCH_PREPARED/pysite"
if [ ! -f "$site/.complete" ]; then
    req="$AUTORLBENCH_PREPARED/accelerate-requirements.txt"
    echo "accelerate==1.13.0 --hash=sha256:cf1a3efb96c18f7b152eb0fa7490f3710b19c3f395699358f08decca2b8b62e0" > "$req"
    _pip_args=(--no-cache-dir --no-deps --only-binary :all: --require-hashes --target "$site")
    if [ -n "${AUTORLBENCH_PIP_INDEX_URL:-}" ]; then
        _pip_args+=(--index-url "$AUTORLBENCH_PIP_INDEX_URL")
        if [ -n "${AUTORLBENCH_PIP_TRUSTED_HOST:-}" ]; then
            _pip_args+=(--trusted-host "$AUTORLBENCH_PIP_TRUSTED_HOST")
        fi
    fi
    python3 -m pip install "${_pip_args[@]}" -r "$req"
    touch "$site/.complete"
fi
PYTHONPATH="$site" python3 -c 'import accelerate; assert accelerate.__version__ == "1.13.0", accelerate.__version__'
if ! grep -qs "^PYTHONPATH=" "$AUTORLBENCH_PREPARED/env"; then
    echo "PYTHONPATH=$site" >> "$AUTORLBENCH_PREPARED/env"
fi

# --- Policy model -------------------------------------------------------------
# Pinned revision: Qwen/Qwen3.5-4B @ 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
python3 "$env_dir/autorlbench_fetch.py" hf \
    --repo Qwen/Qwen3.5-4B \
    --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
    --allow LICENSE \
    --allow chat_template.jinja \
    --allow config.json \
    --allow merges.txt \
    --allow model.safetensors-00001-of-00002.safetensors \
    --allow model.safetensors-00002-of-00002.safetensors \
    --allow model.safetensors.index.json \
    --allow preprocessor_config.json \
    --allow tokenizer.json \
    --allow tokenizer_config.json \
    --allow video_preprocessor_config.json \
    --allow vocab.json \
    --expect model.safetensors-00001-of-00002.safetensors=26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61 \
    --expect-size model.safetensors-00001-of-00002.safetensors=5329398688 \
    --expect model.safetensors-00002-of-00002.safetensors=cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188 \
    --expect-size model.safetensors-00002-of-00002.safetensors=3990429408 \
    --expect tokenizer.json=5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42 \
    --expect-size tokenizer.json=12807982 \
    --dest "$W/models/Qwen3.5-4B"

# --- Dataset ------------------------------------------------------------------
# Pinned revision: openai/gsm8k @ 740312add88f781978c0658806c59bc2815b9866
python3 "$env_dir/autorlbench_fetch.py" hf \
    --repo openai/gsm8k \
    --type dataset \
    --revision 740312add88f781978c0658806c59bc2815b9866 \
    --allow README.md \
    --allow main/train-00000-of-00001.parquet \
    --allow main/test-00000-of-00001.parquet \
    --expect main/train-00000-of-00001.parquet=ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d \
    --expect-size main/train-00000-of-00001.parquet=2306545 \
    --expect main/test-00000-of-00001.parquet=ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59 \
    --expect-size main/test-00000-of-00001.parquet=419088 \
    --dest "$W/raw/gsm8k"

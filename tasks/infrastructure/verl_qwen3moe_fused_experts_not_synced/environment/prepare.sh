#!/usr/bin/env bash
# Qwen3-30B-A3B / GSM8K — prepare stage.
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
# Pinned revision: Qwen/Qwen3-30B-A3B-Instruct-2507 @ 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe
python3 "$env_dir/autorlbench_fetch.py" hf \
    --repo Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --revision 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe \
    --allow LICENSE \
    --allow config.json \
    --allow generation_config.json \
    --allow merges.txt \
    --allow model-00001-of-00016.safetensors \
    --allow model-00002-of-00016.safetensors \
    --allow model-00003-of-00016.safetensors \
    --allow model-00004-of-00016.safetensors \
    --allow model-00005-of-00016.safetensors \
    --allow model-00006-of-00016.safetensors \
    --allow model-00007-of-00016.safetensors \
    --allow model-00008-of-00016.safetensors \
    --allow model-00009-of-00016.safetensors \
    --allow model-00010-of-00016.safetensors \
    --allow model-00011-of-00016.safetensors \
    --allow model-00012-of-00016.safetensors \
    --allow model-00013-of-00016.safetensors \
    --allow model-00014-of-00016.safetensors \
    --allow model-00015-of-00016.safetensors \
    --allow model-00016-of-00016.safetensors \
    --allow model.safetensors.index.json \
    --allow tokenizer.json \
    --allow tokenizer_config.json \
    --allow vocab.json \
    --expect model-00001-of-00016.safetensors=afe775cbdefb257e1bf1d8551fb930bd4b78d74da0b10bbb651f6b6a6f67c325 \
    --expect-size model-00001-of-00016.safetensors=3998893112 \
    --expect model-00002-of-00016.safetensors=c0eefe9ed74050f4144fcb1b614c6915462e756b6673a9cca67f446b00c3434f \
    --expect-size model-00002-of-00016.safetensors=3999974192 \
    --expect model-00003-of-00016.safetensors=18ebd81e648667b1513786fc75886044e8ccb06b04562a35cbea59a41e4bcbbf \
    --expect-size model-00003-of-00016.safetensors=3997360832 \
    --expect model-00004-of-00016.safetensors=5df2f491c8c96651963a0d84db89d7647febc0e5f4f96cc67c2edac2d4a731b2 \
    --expect-size model-00004-of-00016.safetensors=3999975056 \
    --expect model-00005-of-00016.safetensors=276477e938cd0de42c967faa7c10bc03a1a4b3e82135d5e17469152d0dd5374e \
    --expect-size model-00005-of-00016.safetensors=3999975400 \
    --expect model-00006-of-00016.safetensors=ac03cec889c40085113ddcb8f73216a157e7b83f06bb37aaf6a4699b84fa4abe \
    --expect-size model-00006-of-00016.safetensors=3999975400 \
    --expect model-00007-of-00016.safetensors=382aee85a70fccca2bde6043a0aefc16f3fd2e87e2a8d1ccf1eba442f7a98e92 \
    --expect-size model-00007-of-00016.safetensors=3999975472 \
    --expect model-00008-of-00016.safetensors=effec719bf78d74170f294d94f1240b8f6f30c5402a04a3dc2cb42c8cdaa101a \
    --expect-size model-00008-of-00016.safetensors=3997362064 \
    --expect model-00009-of-00016.safetensors=6f272f00be2100f34d3a0463fb6e66b106f015bbc9aaba02b1898a102938d7c1 \
    --expect-size model-00009-of-00016.safetensors=3999975408 \
    --expect model-00010-of-00016.safetensors=c2bc4101cde6b7c9dda36bbdff815c2ff19541d7732e94d306d87a0806c133b3 \
    --expect-size model-00010-of-00016.safetensors=3999975400 \
    --expect model-00011-of-00016.safetensors=adb34c5b4c1e4c85527218638c246181ffb7763ed033c0f3d09f5242e7022712 \
    --expect-size model-00011-of-00016.safetensors=3999975408 \
    --expect model-00012-of-00016.safetensors=d4276b408eca9c249fd317f725074e9a443107ca6cfd518d5cea3911f1cefce2 \
    --expect-size model-00012-of-00016.safetensors=3987924896 \
    --expect model-00013-of-00016.safetensors=c7070b4e079477665f2a6f5a26704bdcbd757afa4b7edc3d628128abe9157c51 \
    --expect-size model-00013-of-00016.safetensors=3999975088 \
    --expect model-00014-of-00016.safetensors=c50e816929903e80e9e6ca4d6eec3b643a50478e61407495fbc10f3c999b0fd5 \
    --expect-size model-00014-of-00016.safetensors=3999975400 \
    --expect model-00015-of-00016.safetensors=5351255875a9b79507db1357e61f109ec880fd3e4a2000d5f7c51494aa77d288 \
    --expect-size model-00015-of-00016.safetensors=3999975400 \
    --expect model-00016-of-00016.safetensors=fa5623e55641935f938894cc91090732452ef22da12596e857c8dff4fa71627b \
    --expect-size model-00016-of-00016.safetensors=1085307128 \
    --expect tokenizer.json=aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4 \
    --expect-size tokenizer.json=11422654 \
    --dest "$W/models/Qwen3-30B-A3B-Instruct-2507"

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

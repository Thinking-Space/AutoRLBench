#!/usr/bin/env bash
# Prepare runtime assets inside the shared vllm0.11-torch2.8-cu128 image.
set -euo pipefail
: "${AUTORLBENCH_WORKSPACE:?}"
W="$AUTORLBENCH_WORKSPACE"
mkdir -p "$W/.tmp" "$W/.home"
export HOME="$W/.home" TMPDIR="$W/.tmp"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1

for _kv in CUDA_DEVICE_ORDER=PCI_BUS_ID TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1; do
    if ! grep -qs "^${_kv%%=*}=" "${AUTORLBENCH_PREPARED}/env" 2>/dev/null; then
        echo "$_kv" >> "${AUTORLBENCH_PREPARED}/env"
    fi
done

site="$AUTORLBENCH_PREPARED/pysite"
if [ ! -d "$site/transformers" ]; then
    _pip_args=(--no-cache-dir --no-deps --only-binary :all: --target "$site")
    if [ -n "${AUTORLBENCH_PIP_INDEX_URL:-}" ]; then
        _pip_args+=(--index-url "$AUTORLBENCH_PIP_INDEX_URL")
        if [ -n "${AUTORLBENCH_PIP_TRUSTED_HOST:-}" ]; then
            _pip_args+=(--trusted-host "$AUTORLBENCH_PIP_TRUSTED_HOST")
        fi
    fi
    python3 -m pip install "${_pip_args[@]}" \
        transformers==4.57.6 datasets==4.7.0 accelerate==1.15.0 huggingface_hub==0.36.0
fi

export PYTHONPATH="$W:$W/src:$site${PYTHONPATH:+:$PYTHONPATH}"
if ! grep -qs "^PYTHONPATH=" "${AUTORLBENCH_PREPARED}/env" 2>/dev/null; then
    echo "PYTHONPATH=/workspace:/workspace/src:$site" >> "${AUTORLBENCH_PREPARED}/env"
fi

if [ ! -f "$site/sitecustomize.py" ]; then
    cat > "$site/sitecustomize.py" <<'STUB'
import sys

sys.modules.setdefault("vllm", None)
STUB
fi

PYTHONPATH="$site" python3 - <<'PYEOF'
import importlib.util, transformers, datasets, accelerate, huggingface_hub
assert transformers.__version__ == "4.57.6", transformers.__version__
assert datasets.__version__ == "4.7.0", datasets.__version__
assert accelerate.__version__ == "1.15.0", accelerate.__version__
assert huggingface_hub.__version__ == "0.36.0", huggingface_hub.__version__
assert importlib.util.find_spec("vllm") is None, "vllm sentinel not active"
PYEOF

# Every remote asset is fetched at a pinned commit and its loadable files are hashed against
# environment/pins/*.json; a drifted snapshot fails here instead of at grading time.
mkdir -p "$W/models" "$W/data"
fetch() { python3 "$AUTORLBENCH_ENVIRONMENT/fetch_hf.py" "$@"; }
pins="$AUTORLBENCH_ENVIRONMENT/pins"
fetch --repo Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
    --manifest "$pins/policy.json" --dest "$W/models/policy"
fetch --repo Hello-SimpleAI/chatgpt-detector-roberta --revision d2b342c61775d5dd0221808a79983ed3b86ffd86 \
    --manifest "$pins/hc3_detector.json" --dest "$W/models/hc3_detector"
fetch --repo princeton-nlp/sup-simcse-roberta-large --revision 96d164d9950b72f4ce179cb1eb3414de0910953f \
    --manifest "$pins/simcse.json" --dest "$W/models/simcse"
fetch --repo openai-community/gpt2 --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e \
    --manifest "$pins/gpt2.json" --dest "$W/models/gpt2"
# Drop export formats the run never loads (workspace links only; the shared cache keeps them).
rm -rf "$W/models/gpt2/onnx"
rm -f "$W"/models/gpt2/*.tflite "$W"/models/gpt2/*.h5 "$W"/models/gpt2/*.ot "$W"/models/*/flax_model.msgpack
fetch --type dataset --repo Hello-SimpleAI/HC3 --revision 4d0ff18143b5a7e1b1e79beb540c04549d1e59d3 \
    --manifest "$pins/hc3.json" --dest "$W/data/hc3"
python3 "$AUTORLBENCH_ENVIRONMENT/make_heldout.py" --hc3 "$W/data/hc3/all.jsonl" --out "$W/data/heldout.jsonl"
test "$(wc -l < "$W/data/heldout.jsonl")" -eq 600
echo "f6f62dd1035c5d877613bc921e56da63ca676e408c6e6dc9a4472c3631bbd2b2  $W/data/heldout.jsonl" | sha256sum -c -

# Distribution metadata for the vendored TRL (imports still resolve to $W/src, which is first on PYTHONPATH).
[ -d "$site/trl" ] || python3 -m pip install --no-cache-dir --no-deps --no-build-isolation --target "$site" "$W"
rm -rf "$W/build" "$W"/src/*.egg-info "$W"/*.egg-info

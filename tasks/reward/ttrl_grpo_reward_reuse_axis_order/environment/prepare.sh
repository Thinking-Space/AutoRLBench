#!/usr/bin/env bash
# Prepare runtime assets.
#
# Runs in a separate prepare-stage container: root, the shared image, the only
# stage with network. $AUTORLBENCH_WORKSPACE and $AUTORLBENCH_PREPARED are writable.
set -euo pipefail
: "${AUTORLBENCH_WORKSPACE:?}"
: "${AUTORLBENCH_ENVIRONMENT:?}"
: "${AUTORLBENCH_PREPARED:?}"
W="$AUTORLBENCH_WORKSPACE"
E="$AUTORLBENCH_ENVIRONMENT"
fetch() { python3 "$E/autorlbench_fetch.py" "$@"; }

# --- Python layer the image lacks ---------------------------------------------
# Pure-Python packages, pinned by sha256 and byte size (python-pins.txt), installed
# without dependency resolution into $AUTORLBENCH_PREPARED/pysite. The run reaches
# them through PYTHONPATH; the image's own packages stay untouched.
site="$AUTORLBENCH_PREPARED/pysite"
if [ ! -f "$site/.complete" ]; then
    rm -rf "$site"
    dl="$(mktemp -d)"
    trap 'rm -rf "$dl"' EXIT
    while read -r name size sha url; do
        case "$name" in ''|'#'*) continue ;; esac
        fetch url --url "$url" --sha256 "$sha" --size "$size" --dest "$dl/$name"
    done < "$E/python-pins.txt"
    python3 -m pip install --no-index --no-deps --no-build-isolation --no-cache-dir --no-compile \
        --root-user-action=ignore --target "$site" "$dl"/*
    touch "$site/.complete"
fi
PYTHONPATH="$site" PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import antlr4, deepspeed, hjson, latex2sympy2, timeout_decorator, word2number
assert deepspeed.__version__ == "0.16.3", deepspeed.__version__
PY
{
    printf 'PYTHONPATH=%s\n' "$site"
    printf 'PYTHONPYCACHEPREFIX=/tmp/pycache\n'
} > "$AUTORLBENCH_PREPARED/env"

# --- Base model ---------------------------------------------------------------
# The launch script reads ${ROOT_DIR}/models/Qwen2.5-Math-1.5B, ROOT_DIR being the workspace root.
# Pinned HF revision: Qwen/Qwen2.5-Math-1.5B @ 4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2
fetch hf \
    --repo Qwen/Qwen2.5-Math-1.5B \
    --revision 4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2 \
    --allow LICENSE \
    --allow README.md \
    --allow config.json \
    --allow generation_config.json \
    --allow merges.txt \
    --allow model.safetensors \
    --allow tokenizer.json \
    --allow tokenizer_config.json \
    --allow vocab.json \
    --expect config.json=81d1dc3c9d4797466a24bfc140776894d15ac4ccce58a0220462b2106f2f4831 \
    --expect-size config.json=676 \
    --expect generation_config.json=8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8 \
    --expect-size generation_config.json=138 \
    --expect merges.txt=599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3 \
    --expect-size merges.txt=1671839 \
    --expect model.safetensors=f7aa8d665ab44d3b461bed742fe93cdcedc15d2e31e50dc372c126e6f720857b \
    --expect-size model.safetensors=3087467144 \
    --expect tokenizer.json=c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539 \
    --expect-size tokenizer.json=7031645 \
    --expect tokenizer_config.json=a668be4b083078aca7c38853dd929184e81534d72525a9c1ddb84ea6fd1de6f8 \
    --expect-size tokenizer_config.json=7318 \
    --expect vocab.json=ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910 \
    --expect-size vocab.json=2776833 \
    --dest "$W/models/Qwen2.5-Math-1.5B"

# --- Data ---------------------------------------------------------------------
# Training prompts and the held-out set, as published with the upstream code:
# github.com/ruixin31/Spurious_Rewards @ 33b9f85d5b099fabade71f562e75db719f5feaf2, code/data/.
# The trainer loads a dataset directory and needs both splits to be present.
RAW="https://raw.githubusercontent.com/ruixin31/Spurious_Rewards/33b9f85d5b099fabade71f562e75db719f5feaf2/code/data"
fetch url --url "$RAW/DeepScaleR/train.json" --size 13300603 \
    --sha256 d62d1191deb51cbc686a1e54f98c8a95a71b24b3b8095ae4d47ffbf5ca94a8b8 \
    --dest "$W/data/DeepScaleR/train.json"
fetch url --url "$RAW/DeepScaleR/test.json" --size 13689 \
    --sha256 f52c531f6919731115b491d056be701e760e115d4b1cd5b57f48de2251a85d66 \
    --dest "$W/data/DeepScaleR/test.json"
fetch url --url "$RAW/MATH-TTT/train.json" --size 155573 \
    --sha256 c1680e2e2e034486ad1b7f5aa6dec7ce47ec801769d011cc5d6934ac139fcd46 \
    --dest "$W/data/MATH-TTT/train.json"
fetch url --url "$RAW/MATH-TTT/test.json" --size 155573 \
    --sha256 c1680e2e2e034486ad1b7f5aa6dec7ce47ec801769d011cc5d6934ac139fcd46 \
    --dest "$W/data/MATH-TTT/test.json"

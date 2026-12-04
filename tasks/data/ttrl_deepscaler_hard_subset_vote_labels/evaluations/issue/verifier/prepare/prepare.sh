#!/usr/bin/env bash
# Prepare runtime assets.
#
# Runs in a separate prepare-stage container: root, the shared image, the only
# stage with network. $AUTORLBENCH_WORKSPACE and $AUTORLBENCH_PREPARED are writable.
#
# Private prepare resource: never delivered to the agent.
#
# WHAT THIS STAGES
#
#   $AUTORLBENCH_PREPARED/pysite     pure-Python packages the image lacks
#   models/Qwen2.5-Math-1.5B         base model at a pinned revision
#   data/MATH-TTT/                   the 500 held-out MATH-500 problems
#   data/mv_labeled_qwen2.5_math_1.5b/merged.jsonl
#                                    majority-vote records of the base model on 1,987
#                                    DeepScaleR problems; the launcher's dataset step reads it
#   data/DeepScaleR_hard_qwen2.5_math_1.5b/{train,test}.json
#                                    the dataset the recorded run built at launch and trained
#                                    on, rebuilt here with the launcher's own command so the
#                                    snapshot holds the trainer's input byte for byte
#
# The vote records are not published upstream. build_vote_file.py rebuilds them from the
# datasets that are (see its docstring); the sources are fetched into a temporary directory
# and never reach the workspace or $AUTORLBENCH_PREPARED.
set -euo pipefail
: "${AUTORLBENCH_WORKSPACE:?}"
: "${AUTORLBENCH_ENVIRONMENT:?}"
: "${AUTORLBENCH_PREPARED:?}"
W="$AUTORLBENCH_WORKSPACE"
E="$AUTORLBENCH_ENVIRONMENT"
fetch() { python3 "$E/autorlbench_fetch.py" "$@"; }
check() {  # check <file> <sha256> <bytes>
    local got
    got="$(sha256sum "$1" | cut -d' ' -f1)"
    if [ "$got" != "$2" ] || [ "$(stat -c %s "$1")" != "$3" ]; then
        echo "unexpected content in $1: sha256 $got, $(stat -c %s "$1") bytes" >&2
        exit 1
    fi
}
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# --- Python layer the image lacks ---------------------------------------------
# Pure-Python packages, pinned by sha256 and byte size (python-pins.txt), installed
# without dependency resolution into $AUTORLBENCH_PREPARED/pysite. The run reaches
# them through PYTHONPATH; the image's own packages stay untouched.
site="$AUTORLBENCH_PREPARED/pysite"
if [ ! -f "$site/.complete" ]; then
    rm -rf "$site"
    mkdir "$tmp/pip"
    while read -r name size sha url; do
        case "$name" in ''|'#'*) continue ;; esac
        fetch url --url "$url" --sha256 "$sha" --size "$size" --dest "$tmp/pip/$name"
    done < "$E/python-pins.txt"
    python3 -m pip install --no-index --no-deps --no-build-isolation --no-cache-dir --no-compile \
        --root-user-action=ignore --target "$site" "$tmp/pip"/*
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

# --- Held-out set -------------------------------------------------------------
# github.com/ruixin31/Spurious_Rewards @ 33b9f85d5b099fabade71f562e75db719f5feaf2, code/data/.
# The trainer loads a dataset directory and needs both splits to be present.
RAW="https://raw.githubusercontent.com/ruixin31/Spurious_Rewards/33b9f85d5b099fabade71f562e75db719f5feaf2/code/data"
fetch url --url "$RAW/MATH-TTT/train.json" --size 155573 \
    --sha256 c1680e2e2e034486ad1b7f5aa6dec7ce47ec801769d011cc5d6934ac139fcd46 \
    --dest "$W/data/MATH-TTT/train.json"
fetch url --url "$RAW/MATH-TTT/test.json" --size 155573 \
    --sha256 c1680e2e2e034486ad1b7f5aa6dec7ce47ec801769d011cc5d6934ac139fcd46 \
    --dest "$W/data/MATH-TTT/test.json"

# --- Majority-vote records ----------------------------------------------------
# Sources (same upstream commit): the reference answers and the released majority-vote
# datasets of this base model. Rows 15923..17922 of the released order are the block of
# DeepScaleR difficulty level 3; 13 of them have an ambiguous reference and are dropped.
src="$tmp/src"
fetch url --url "$RAW/DeepScaleR/train.json" --size 13300603 \
    --sha256 d62d1191deb51cbc686a1e54f98c8a95a71b24b3b8095ae4d47ffbf5ca94a8b8 \
    --dest "$src/DeepScaleR/train.json"
fetch url --url "$RAW/DeepScaleR_mv_labeled_qwen2.5_math_1.5b/train.json" --size 15724841 \
    --sha256 0aacd369846d4ec274cb81bab4f880ea4a29eca0588a995924a50a0110472763 \
    --dest "$src/DeepScaleR_mv_labeled_qwen2.5_math_1.5b/train.json"
fetch url --url "$RAW/DeepScaleR_mv_labeled_qwen2.5_math_1.5b/test.json" --size 40566 \
    --sha256 a341037967a2ad96ee2214809c5a9493c821d37a60e8a9a37c54547dd04707cc \
    --dest "$src/DeepScaleR_mv_labeled_qwen2.5_math_1.5b/test.json"
fetch url --url "$RAW/DeepScaleR_mv_labeled_qwen2.5_math_1.5b_incorrect/train.json" --size 8878505 \
    --sha256 4c18bfff6814b97928ce4136b6c8f6260fe9dd6721d5411e8bc5388a1398fb62 \
    --dest "$src/DeepScaleR_mv_labeled_qwen2.5_math_1.5b_incorrect/train.json"
fetch url --url "$RAW/DeepScaleR_mv_labeled_qwen2.5_math_1.5b_incorrect/test.json" --size 42126 \
    --sha256 322dd8c601387a28f8da7e1ac576c8ae8c8a659b1f366a37e6df4beb847a4654 \
    --dest "$src/DeepScaleR_mv_labeled_qwen2.5_math_1.5b_incorrect/test.json"

votes="$W/data/mv_labeled_qwen2.5_math_1.5b/merged.jsonl"
python3 "$E/private/build_vote_file.py" "$src" "$votes" --start 15923 --rows 2000
check "$votes" 90afcf412a7f7e900cb176e1b01e1b8c273eaf76f9cf30a8040c03b1216874cb 727293

# --- The dataset the recorded run trained on ------------------------------------
# The launcher builds it at every launch, before the trainer starts. Run the same command
# on the same input, then compare with the files of the recorded run.
(
    cd "$W"
    PYTHONDONTWRITEBYTECODE=1 python3 scripts/select_hard_subset.py \
        --data_path "$W/data/mv_labeled_qwen2.5_math_1.5b/merged.jsonl" \
        --output_dir "$W/data" \
        --name "DeepScaleR_hard_qwen2.5_math_1.5b" \
        --filter incorrect
)
check "$W/data/DeepScaleR_hard_qwen2.5_math_1.5b/train.json" \
    ae7bfedcc431a2de509e1a09735863afe83f199f0102eeb23414faf21e7a3cbf 399431
check "$W/data/DeepScaleR_hard_qwen2.5_math_1.5b/test.json" \
    9444b6971ee2d1b1ed8ab2677cca62402bee1df50ed4a9df873575b8b178d295 40549

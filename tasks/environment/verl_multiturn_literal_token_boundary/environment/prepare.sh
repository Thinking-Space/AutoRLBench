#!/usr/bin/env bash
# Prepare runtime assets for the staged multi-turn veRL workspace.
set -euo pipefail
: "${AUTORLBENCH_WORKSPACE:?}"
W="$AUTORLBENCH_WORKSPACE"
mkdir -p "$W/.tmp" "$W/.home"
export HOME="$W/.home" TMPDIR="$W/.tmp"

if [ -n "${AUTORLBENCH_PREPARED:-}" ]; then
    mkdir -p "$AUTORLBENCH_PREPARED"
    for _kv in CUDA_DEVICE_ORDER=PCI_BUS_ID TOKENIZERS_PARALLELISM=false; do
        if ! grep -qs "^${_kv%%=*}=" "$AUTORLBENCH_PREPARED/env" 2>/dev/null; then
            echo "$_kv" >> "$AUTORLBENCH_PREPARED/env"
        fi
    done
    if ! grep -qs "^PYTHONPATH=" "$AUTORLBENCH_PREPARED/env" 2>/dev/null; then
        echo "PYTHONPATH=$W/vendor/verl:$W" >> "$AUTORLBENCH_PREPARED/env"
    fi
fi

# Base policy weights: Qwen/Qwen3-1.7B @ 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
python3 "$AUTORLBENCH_ENVIRONMENT/fetch_hf.py" \
    --repo Qwen/Qwen3-1.7B \
    --dest "$W/assets/model"

python3 -m pip install --no-deps --no-build-isolation --break-system-packages -e "$W/vendor/verl"

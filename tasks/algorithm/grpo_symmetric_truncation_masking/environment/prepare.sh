#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${AUTORLBENCH_MODELS:-/models}"
DATASETS_DIR="${AUTORLBENCH_DATASETS:-/datasets}"
PREPARED_DIR="${AUTORLBENCH_PREPARED:-/prepared}"
mkdir -p "$MODELS_DIR" "$DATASETS_DIR/alfworld" "$PREPARED_DIR/pysite"

# 1. Fetch pinned Qwen/Qwen3-4B
python3 "$SCRIPT_DIR/fetch_hf.py" \
  --repo Qwen/Qwen3-4B \
  --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --dest "$MODELS_DIR/Qwen3-4B"

# 2. Install alfworld==0.4.2 pure-Python/textworld layer into $PREPARED_DIR/pysite
pip install --no-cache-dir --target "$PREPARED_DIR/pysite" "alfworld==0.4.2"

# 3. Download public ALFWorld PDDL game files into $DATASETS_DIR/alfworld
export PYTHONPATH="$PREPARED_DIR/pysite${PYTHONPATH:+:$PYTHONPATH}"
export ALFWORLD_DATA="$DATASETS_DIR/alfworld"
if [ ! -d "$ALFWORLD_DATA/json_2.1.1/valid_unseen" ]; then
  python3 -m alfworld.info --download || "$PREPARED_DIR/pysite/bin/alfworld-download"
fi

cat > "$PREPARED_DIR/env" <<EOF
export PYTHONPATH="$PREPARED_DIR/pysite\${PYTHONPATH:+:\$PYTHONPATH}"
export ALFWORLD_DATA="$DATASETS_DIR/alfworld"
EOF
echo "[prepare] Qwen3-4B and ALFWorld 0.4.2 staged successfully."

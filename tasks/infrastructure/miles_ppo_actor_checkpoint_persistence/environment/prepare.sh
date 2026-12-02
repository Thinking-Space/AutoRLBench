#!/usr/bin/env bash
set -euo pipefail
: "${AUTORLBENCH_WORKSPACE:?}"
: "${AUTORLBENCH_PREPARED:?}"
: "${AUTORLBENCH_ENVIRONMENT:?}"
: "${AUTORLBENCH_MODELS:?}"
: "${AUTORLBENCH_DATASETS:?}"

TASK_PYTHON=/opt/sglang/bin/python3
test -x "$TASK_PYTHON"

# The bundled pure-Python source is pinned to
# radixark/Megatron-LM @ f148a32b4385b758b66a77c9c3ad1641f1295d4b.
# No pip install, compiled extension rebuild, or Torch/CUDA replacement occurs.
"$TASK_PYTHON" "$AUTORLBENCH_ENVIRONMENT/stage_megatron.py"

# Generic, read-only instrumentation; no repair, oracle, or grading thresholds.
cp -R "$AUTORLBENCH_ENVIRONMENT/observation" "$AUTORLBENCH_PREPARED/observation"

# Qwen/Qwen3-4B @ 1cfa9a7208912126459214e8b04321603b3df60c
# zhuzilin/dapo-math-17k @ 2e65612930298bde4c5d58fd97b3f23a483aaff9
# openai/gsm8k @ 740312add88f781978c0658806c59bc2815b9866 (independent generation probe)
# stage_assets.py fills revision-keyed caches and verifies every allowlisted file
# before invoking the shared, byte-identical fetch_hf.py for materialization.
"$TASK_PYTHON" "$AUTORLBENCH_ENVIRONMENT/stage_assets.py"

TASK_MEGATRON_PATH="$AUTORLBENCH_PREPARED/pysite"
cat > "$AUTORLBENCH_PREPARED/env" <<EOF
PYTHONPATH=$AUTORLBENCH_WORKSPACE:$TASK_MEGATRON_PATH
EOF

# Harbor build-time prepare has no CUDA. In that case conversion is deferred to
# the offline training entry point; the pinned assets are already complete.
MEGATRON_PATH="$TASK_MEGATRON_PATH" \
PYTHONPATH="$AUTORLBENCH_WORKSPACE:$TASK_MEGATRON_PATH" \
    "$TASK_PYTHON" "$AUTORLBENCH_WORKSPACE/run_ppo.py" --prepare-only

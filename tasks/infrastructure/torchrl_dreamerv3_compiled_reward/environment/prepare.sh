#!/usr/bin/env bash
set -euo pipefail

: "${AUTORLBENCH_WORKSPACE:?}"
: "${AUTORLBENCH_PREPARED:?}"
: "${AUTORLBENCH_ENVIRONMENT:?}"
: "${AUTORLBENCH_DATASETS:?}"

test -f "$AUTORLBENCH_WORKSPACE/rl/torchrl/__init__.py"
test -f "$AUTORLBENCH_WORKSPACE/rl/sota-implementations/dreamer_v3/train.py"
python3 -B "$AUTORLBENCH_ENVIRONMENT/fetch_assets.py" \
  --manifest "$AUTORLBENCH_ENVIRONMENT/private/assets.json" \
  --target "$AUTORLBENCH_PREPARED/pysite" \
  --cache-dir "$AUTORLBENCH_DATASETS/python-assets"

PYTHONPATH="$AUTORLBENCH_WORKSPACE/rl:$AUTORLBENCH_PREPARED/pysite" \
PYTHONDONTWRITEBYTECODE=1 python3 -B - <<'PY'
import importlib.metadata as metadata
from pathlib import Path
import os
import torch
import torchrl
import tensordict
import hydra
import gymnasium
import hoptorch
from torchrl.trainers.algorithms import DreamerV3OptimizationStepper

root = (Path(os.environ["AUTORLBENCH_WORKSPACE"]) / "rl").resolve()
assert Path(torchrl.__file__).resolve().is_relative_to(root), "Wrong framework source"
assert tuple(map(int, torch.__version__.split("+")[0].split(".")[:2])) >= (2, 11)
for package in ("tensordict", "pyvers", "hoptorch", "hydra-core", "omegaconf", "antlr4-python3-runtime", "PyYAML", "gymnasium", "farama-notifications"):
    print("[prepare]", package, metadata.version(package))
environment = gymnasium.make("Pendulum-v1", render_mode=None)
observation, info = environment.reset(seed=100)
environment.step(environment.action_space.sample())
environment.close()
print("[prepare] Source imports and real environment reset/step succeeded; no learner update claimed.")
PY

touch "$AUTORLBENCH_PREPARED/pysite/.complete"
printf '%s\n' \
  "PYTHONPATH=$AUTORLBENCH_WORKSPACE/rl:$AUTORLBENCH_PREPARED/pysite" \
  'PYTHONDONTWRITEBYTECODE=1' \
  > "$AUTORLBENCH_PREPARED/env"

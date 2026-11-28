#!/usr/bin/env bash
# host_port_reward_contamination: asset-free prepare stage.
# Runs in the digest-pinned Slime v0.3.2 shared image; no network is needed.
set -euo pipefail
: "${AUTORLBENCH_WORKSPACE:?}"
: "${AUTORLBENCH_PREPARED:?}"

expected_train=680c0095e64c27607a5a3ed250c0aba88bd7d6d0fe10796d57dd136a1a30783e
actual_train="$(sha256sum "$AUTORLBENCH_WORKSPACE/train.py" | awk '{print $1}')"
[[ "$actual_train" == "$expected_train" ]] || {
  echo "train.py does not match the recorded experiment" >&2
  exit 1
}
python3 - <<'CHECK'
import importlib.util
if importlib.util.find_spec("torch") is None:
    raise SystemExit("the shared image does not provide PyTorch")
CHECK
mkdir -p "$AUTORLBENCH_PREPARED"
: > "$AUTORLBENCH_PREPARED/env"

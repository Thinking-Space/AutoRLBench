#!/usr/bin/env bash
# Build the same native decision entry point used for the hosted judge receipts.
set -euo pipefail
workspace=${1:?prepared task workspace}
arm=${2:?selfplay, mixed, or tactical}
checkpoint=${3:?path to a locally trained checkpoint}
dest=${4:?new submission directory}
here=$(cd "$(dirname "$0")" && pwd)
case "$arm" in
  selfplay|mixed|tactical) ;;
  *) echo "unknown arm: $arm" >&2; exit 2 ;;
esac
test -f "$workspace/player/main.py"
test -f "$checkpoint"
mkdir "$dest"
cp -R "$workspace/player/." "$dest/"
if [[ "$arm" == tactical ]]; then
  cp "$here/tactical/bundle_agent.py" "$dest/ai.py"
  cp "$here/tactical/bundles.py" "$workspace/train.py" "$dest/"
else
  cp "$here/cnn_agent.py" "$dest/ai.py"
fi
cp "$checkpoint" "$dest/weights.pt"

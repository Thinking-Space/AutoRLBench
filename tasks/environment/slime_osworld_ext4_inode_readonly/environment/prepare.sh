#!/usr/bin/env bash
set -euo pipefail

: "${AUTORLBENCH_WORKSPACE:?}"
: "${AUTORLBENCH_ENVIRONMENT:?}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1

python3 "$AUTORLBENCH_ENVIRONMENT/fetch_osworld_image.py"

image="$AUTORLBENCH_WORKSPACE/assets/Ubuntu.qcow2"
if [[ ! -f "$image" || ! -s "$image" || "$(stat -c %s -- "$image")" != 24460197888 ]]; then
    echo "Expected a 24460197888-byte Ubuntu.qcow2 in assets" >&2
    exit 1
fi

#!/usr/bin/env bash
set -euo pipefail
cd "$AUTORLBENCH_WORKSPACE"
sha256sum -c "$(dirname "$(realpath "$0")")/framework.sha256" --quiet
echo "Verified vendored Miles and Megatron-LM source snapshot"

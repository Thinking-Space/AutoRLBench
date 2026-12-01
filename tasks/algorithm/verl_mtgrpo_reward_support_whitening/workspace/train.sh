#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
: "${AUTORLBENCH_WORKSPACE:?}"
: "${AUTORLBENCH_PREPARED:?}"
: "${AUTORLBENCH_RESULTS:?}"
export PYTHONDONTWRITEBYTECODE=1
exec bash "$AUTORLBENCH_PREPARED/experiment/pipeline/run.sh"

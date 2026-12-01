#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec /opt/sglang/bin/python3 run_ppo.py "$@"

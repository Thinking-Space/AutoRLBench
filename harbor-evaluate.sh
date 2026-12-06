#!/usr/bin/env bash
# Example: ./harbor-evaluate.sh tasks/reward --evaluation-level issue \
#   --judge-model gpt-5.6-terra --issue-votes 3 --agent codex --model MODEL
set -euo pipefail
cd "$(dirname "$0")"
exec python3 -m autorlbench harbor-evaluate "$@"

#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
if [[ -n "${AUTORLBENCH_ISSUE_EVALUATOR:-}" ]]; then
  exec python3 -I "$AUTORLBENCH_ISSUE_EVALUATOR" "$@"
fi
# Repository-local entry point; Harbor supplies the trusted path above.
verifier="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(CDPATH= cd -- "$verifier/../../../../../../" && pwd)"
exec python3 -I "$repo/autorlbench/issue_eval/runner.py" \
  --ground-truth "$verifier/../ground_truth.json" "$@"

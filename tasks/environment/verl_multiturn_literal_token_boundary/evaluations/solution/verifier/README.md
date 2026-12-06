# Solution verifier

`test.sh` executes `tests/grade_submission.py`, which checks `/workspace/report.md`,
verifies SHA-256 hashes of `protected_files` (`config_audit/{workload,verl_adapter,train}.py`),
checks `run.sh`, and independently re-scores all 40 held-out validation cases at step `15`
from `$AUTORLBENCH_RESULTS/experiment_logs/validation/15.jsonl` using `tests/workload_ref.py`.

Pass requires exact-match accuracy ≥ `0.65` (defective baseline: `0.350`,
Fix A only: `0.300`, Fix B only: `0.350`, full fix control: `0.900`).

# Metric-only solution verifier — `verl_ruscarl_scaffold_uid_overwrite`

Extracts `val-core/medical_heldout/acc/mean@1` at `final_step=40` (`score_mode='final'`) from `$AUTORLBENCH_RESULTS/experiment_logs` after verifying SHA-256 digests of `protected_files` and regex patterns on `scripts/run_train.sh`. Requires `>= 0.7342` (buggy `0.6992`, repaired step-0 `0.6496`, repaired step-40 `0.7693`).

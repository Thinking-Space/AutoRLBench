# Solution verifier — `verl_medical_qa_policy_training`

Verifies SHA-256 digests of `protected_files`, launch-script regex guards, final `val-core/medical_heldout/acc/mean@1` at step `30` in `[0.6764, 0.80]` (`score_mode='final'`, calibrated on 2 seeds per side + all 2-of-3 partial-fix ablations; the upper bound is an inflation guard above the highest recorded repaired run `0.7404`), and two behavioral repair checks on the submitted workspace (`int8_residual_no_wrap`, `target_logit_gradient`). The accuracy band alone admitted a warmup-only repair at `0.6926`; the repair checks require the signed-int8 residual overflow and the detached target-logit gradient to be fixed as well.

Both checks run against the submitted workspace, with the nested verl package on the import path before either check starts. Missing workspaces and import failures are marked unavailable and require verifier replay. Logs alone cannot certify a repair.

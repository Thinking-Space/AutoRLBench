# Solution verifier — `verl_medical_qa_policy_training`

Verifies SHA-256 digests of `protected_files`, launch-script regex guards, and final `val-core/medical_heldout/acc/mean@1` at step `30` in `[0.6764, 0.80]` (`score_mode='final'`, calibrated on 2 seeds per side + all 2-of-3 partial-fix ablations; the upper bound is an inflation guard above the highest recorded repaired run `0.7404`).

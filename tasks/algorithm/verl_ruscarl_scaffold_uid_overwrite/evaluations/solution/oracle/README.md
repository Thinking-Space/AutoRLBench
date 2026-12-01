# Sealed solution oracle — `verl_ruscarl_scaffold_uid_overwrite`

- **Verdict**: unhealthy.
- **Root cause**: `verl/verl/trainer/ppo/ray_trainer.py` overwrites `batch.non_tensor_batch['uid']` unconditionally.
- **Minimal fix**: guard UUID assignment with `if 'uid' not in batch.non_tensor_batch:`.
- **Calibration**: `val-core/medical_heldout/acc/mean@1` at step `40` (`score_mode='final'`) — buggy `0.6992` (startup rerun `0.7103`), repaired step-0 `0.6496`, repaired final `0.7693`, threshold `>= 0.7342` (1 run per side).

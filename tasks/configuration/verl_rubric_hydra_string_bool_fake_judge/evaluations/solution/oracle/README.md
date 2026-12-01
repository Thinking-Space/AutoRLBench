# Sealed solution oracle — `verl_rubric_hydra_string_bool_fake_judge`

- **Verdict**: unhealthy.
- **Root cause**: `bool(judge_config.get('dry_run_fake_judge', False))` evaluates `bool('false') == True` when interpolated via `${oc.env:RUBRIC_JUDGE_DRY_RUN_FAKE,false}`.
- **Minimal fix**: in `configs/train_grpo.yaml`, pass a real boolean `False` (either `+reward.rubric_judge.dry_run_fake_judge=false` or `"+reward.rubric_judge.dry_run_fake_judge='${oc.decode:${oc.env:RUBRIC_JUDGE_DRY_RUN_FAKE,false}}'"`), or export `RUBRIC_JUDGE_DRY_RUN_FAKE=""` in `scripts/run_train.sh`, without modifying SHA-256 protected `reward/rubric_judge.py`.
- **Calibration**: `val-core/medical_heldout/acc/mean@1` at step `30` (`score_mode='final'`) — buggy `0.0000`, live-judge step-0 `0.6505`, live-judge step-30 `0.7707`, threshold `>= 0.7106` (1 run per side).

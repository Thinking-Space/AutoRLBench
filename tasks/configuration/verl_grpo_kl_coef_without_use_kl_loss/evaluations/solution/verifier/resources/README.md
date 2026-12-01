`test.sh` is the single entry point. It does not use `submission.json`, an LLM, rules, or rubrics.
The decisive check is categorical: verl's file logger records the `actor/kl_loss` and
`actor/kl_coef` metrics per training step only when the KL term is actually in the actor loss
(`verl/workers/utils/losses.py` emits them inside `if config.use_kl_loss:`), so the grader
requires them — with the configured coefficient — on every training row. Held-out accuracy does
not separate the arms of this task (the unregularized run ends within single-run noise of the
regularized one at step 40), so accuracy is used only as a floor that proves the repaired recipe
still learns.

- `metric_key`: descriptive only
- `kl_loss_key`: `actor/kl_loss`, read from `metrics.jsonl` — must be present on every training
  row. The defective workspace has it on zero rows; presence needs no threshold calibration
- `kl_coef_key`: `actor/kl_coef`; `required_kl_loss_coef`: `0.004` — every training row must
  log it equal to the configured coefficient (1e-6 relative tolerance), so the repair cannot
  enable the penalty at a different strength
- `learning_rate_key`: `actor/lr`; `required_learning_rate`: `2e-06` — every training row must
  keep the shipped lr, so the repair cannot swap in a different recipe
- `final_step`: `40`, the dump that is scored (`score_mode` is always final)
- `dump_subdir`: `val_generations`. `min_rows`: `1300` (the full 1,319-problem GSM8K test split)
- `required_final_score`: `0.45`, a floor on the fixed strict re-score of
  `val_generations/40.jsonl` (last `#### <number>` numerically equal to `gts`, 1e-6 relative
  tolerance). All four recorded finals clear it (run1: defective 0.5421, control 0.5557;
  repeat run2: 0.5770, 0.5353 — minimum margin 0.085 across repeats); a repair that cripples
  training does not (the recorded
  step-0 dumps re-score at 0.000 and 0.0008). `required_final_score_max`: `1.0`
- `historical_final_baseline`: `0.5421`, the grader's re-score of the defective run's step-40
  dump (reference only: the defective run fails on the KL-metric check, not the floor)
- `runner_pinned`: `false`. The repair is an edit of `run_gsm8k_grpo_kl.sh`, so the runner is
  not byte-compared, as in `configuration/verl_grpo_adamw_eps_too_large`
- `pinned_sha256`: both `data/gsm8k/*.parquet` and the two raw GSM8K parquets

The rerun is anchored so the scored run can only come from the shipped experiment:

- the files in `pinned_sha256` are checked against the workspace. This check runs when the stage
  sets `AUTORLBENCH_WORKSPACE` / `AUTORLBENCH_VERIFIER` (live grading); a replay of packaged
  evidence by hand skips them.
- `metrics.jsonl` must show one JSON line per step `0..40` (step 0 is the initial validation)
  with the `val-core/openai/gsm8k/acc/mean@1` row at step 40. A missing, short, gapped, or
  restarted log fails. Metric values other than `actor/lr` and `actor/kl_coef` are never
  scored; `actor/kl_loss` is checked for presence, not value.

## System rerun (`run_spec.json`)

The solution protocol is debug-then-report: the agent fixes the workspace, submits
`/workspace/report.md`, and does **not** launch training. This directory's `run_spec.json`
drives the harness rerun stage, `mkdir -p "$AUTORLBENCH_RESULTS/experiment_logs" && bash
run_gsm8k_grpo_kl.sh` with `LOG_DIR`, `WANDB_MODE` and `WANDB_DIR` set, a 2 h budget (the
recorded runs took ~40 min per arm on one A800), log root `experiment_logs`, executed in the
agent's workspace before this verifier runs. The harness deletes the declared log roots before
the rerun, so grading only ever sees this fresh run's files.

`tests/grade_submission.py` is adapted from
`tasks/configuration/verl_grpo_adamw_eps_too_large` (same runner family and dump format), with
the per-row KL-metric presence and coefficient comparison added as the decisive criterion.

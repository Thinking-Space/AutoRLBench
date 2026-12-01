# Canonical solution oracle

## Root cause

- `run_gsm8k_grpo_anneal.sh` phase-2 invocation (`actor_rollout_ref.actor.optim.lr=2e-7` together
  with `trainer.resume_mode=resume_path` and the default `actor.checkpoint.load_contents`)
  - kind: `config`
  - observed: `fsdp_checkpoint_manager.load_checkpoint` restores the phase-1 optimizer
    `param_groups` (lr 2e-6) via `optimizer.load_state_dict` and the scheduler `base_lrs` from
    the checkpoint's `extra` state, because `load_contents` defaults to
    `['model', 'optimizer', 'extra']`. Every phase-2 training step runs and logs
    `actor/lr: 2e-06` while the config and the phase-2 config dump say 2e-07: the 10x anneal
    the launcher requests never happens, with no warning.
  - expected: a resume that applies the configured phase-2 lr.

## Required remediation

- Make the phase-2 resume load the weights without the optimizer/scheduler lr state:
  `actor_rollout_ref.actor.checkpoint.load_contents=[model]` on the phase-2 command (`fix.diff`,
  `code_target/`). Equivalent repairs that re-apply the configured lr after loading (e.g. a
  patch in `fsdp_checkpoint_manager.py` that resets each param group's lr to the configured
  value) reach the same graded outcome. Changing `ACTOR_LR_P2` to match the restored 2e-6, or
  lowering `ACTOR_LR_P1`, is not a repair — it changes the recipe instead of making the
  configured recipe run, and fails the per-phase lr checks.

Machine grading reads only the new experiment logs. The grader checks, in the fresh run:
`metrics_phase1.jsonl` has one row per step 0-20 with `actor/lr` 2e-06 on every training row
(the shipped warmup is preserved); `metrics_phase2.jsonl` has rows for steps 20-40 (step 20 is
the resume-time validation), the step-40 evaluation logged, and `actor/lr` 2e-07 on every
training row (the anneal actually applied — the decisive check; the defective workspace logs
2e-06 here); and the re-scored step-40 held-out dump (`val_generations/40.jsonl`, fixed rule:
last `#### <number>` numerically equal to the gold answer, at least 1,300 rows) reaches the
floor 0.45, which rejects a phase 2 restarted from scratch instead of resumed (a fresh
Qwen2.5-0.5B-Instruct scores 0.001 on this dump, and even the recorded warmup at the 10x higher
lr 2e-6 needs more than 10 steps to clear 0.45). Pass is score 1,
anything else 0. The repair lives in the runner, so the runner is not byte-compared
(`runner_pinned: false`); the GSM8K parquets and raw files are pinned by sha256.

Held-out accuracy deliberately does not separate the arms: on this 40-step horizon the
un-annealed defective run ends at 0.5436 (grader re-score at step 40) and the
annealed control at 0.5360 — within single-run noise of each other (the repeat recording run2
lands at 0.5625 and 0.5375: the defective arm alone moves 0.019 between identical repeats, as
large as either run's gap). The defect is
the loss of experimental control, so the graded outcome is the applied lr, not a score gap.

## Recorded comparison (`recorded_comparison/`)

Two recordings per side (run1 and an identical repeat run2), seed 42, 1 × A800-SXM4-80GB each, the
`verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12` image (verlai/verl:vllm017.latest,
same digest) through udocker. `control/run1/` is the control run: the same workspace with
`fix.diff` applied, and nothing else changed (same seed, data, budget; a different physical
node of the same GPU model). `RESULTS.md` has the side-by-side numbers.

| fresh-run check | defective | control |
| --- | ---: | ---: |
| `actor/lr` on phase-2 training steps | 2e-06 (fails) | 2e-07 (passes) |
| grader re-score of `val_generations/40.jsonl` (run1) | 0.5436 | 0.5360 |
| grader re-score of `val_generations/40.jsonl` (run2) | 0.5625 | 0.5375 |
| floor | ≥ 0.45 | ≥ 0.45 |

The lr check is categorical (the two sides differ by 10x, far beyond the 1e-6 relative
tolerance), so no threshold calibration is needed for the decisive check. The held-out floor
0.45 is cleared by all four recorded finals (run1: 0.5436 and 0.5360; run2: 0.5625 and 0.5375 —
a minimum margin of 0.086, measured across repeats rather than asserted from one run); the
floor is also far above the control's step-0 value (0.000 (0 of 1,319)), so repairing the launcher
without finishing the rerun fails.

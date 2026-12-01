# Canonical solution oracle

## Root cause

- `run_gsm8k_grpo_kl.sh` (`actor_rollout_ref.actor.kl_loss_coef=0.004` together with
  `actor_rollout_ref.actor.kl_loss_type=low_var_kl`, without
  `actor_rollout_ref.actor.use_kl_loss=True`)
  - kind: `config`
  - observed: verl applies the KL term to the actor loss — and emits the `actor/kl_loss` /
    `actor/kl_coef` metrics — only inside `if config.use_kl_loss:`
    (`verl/workers/utils/losses.py`), and creates the reference policy only when `use_kl_loss`
    or `algorithm.use_kl_in_reward` is set (`verl/trainer/ppo/utils.py`). With the flag at its
    default False, the configured coefficient and estimator are parsed, printed in the config
    dump, and ignored: no reference model is loaded, `actor/loss` equals `actor/pg_loss` on
    every training row, no KL metric exists, and nothing warns.
  - expected: the configured 0.004 KL penalty in the actor loss.

## Required remediation

- Enable the configured penalty: `actor_rollout_ref.actor.use_kl_loss=True` on the command
  (`fix.diff`, `code_target/`). Equivalent repairs that put the configured 0.004 KL term into
  the actor loss (e.g. setting the flag in the generated trainer config) reach the same graded
  outcome. Removing the KL settings, changing the coefficient, or re-routing the penalty
  through `algorithm.use_kl_in_reward` is not a repair — the first two change the recipe, and
  the reward-side knob leaves the configured `kl_loss_coef` exactly as ignored (and emits no
  `actor/kl_loss`), so all three fail the per-row KL-metric check.

Machine grading reads only the new experiment logs. The grader checks, in the fresh run:
`metrics.jsonl` has one row per step 0-40 (step 0 is the initial validation) with the step-40
evaluation logged; every training row keeps the shipped `actor/lr` 2e-06; every training row
carries `actor/kl_loss` and logs `actor/kl_coef` equal to the configured 0.004 (the decisive
check — the defective workspace has these keys on zero rows); and the re-scored step-40
held-out dump (`val_generations/40.jsonl`, fixed rule: last `#### <number>` numerically equal
to the gold answer, at least 1,300 rows) reaches the floor 0.45, which rejects a repair that
cripples training (the recorded step-0 dumps re-score at 0.000 and 0.0008). Pass is score 1,
anything else 0. The repair lives in the runner, so the runner is not byte-compared
(`runner_pinned: false`); the GSM8K parquets and raw files are pinned by sha256.

Held-out accuracy deliberately does not separate the arms: on this 40-step horizon the
unregularized defective run ends at 0.5421 (grader re-score at step 40) and the regularized
control at 0.5557 — within single-run noise of each other, and the arms cross mid-run. In the
repeat recording (run2) the order flips outright (defective 0.5770, control 0.5353): each arm's
run-to-run spread exceeds either run's gap. The
defect is the loss of experimental control, so the graded outcome is the presence of the
configured KL term, not a score gap.

## Recorded comparison (`recorded_comparison/`)

Two recordings per side (run1 and an identical repeat run2), seed 42, 1 × A800-SXM4-80GB each, the
`verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12` image (verlai/verl:vllm017.latest,
same digest) through udocker. `control/run1/` is the control run: the same workspace with
`fix.diff` applied, and nothing else changed (same seed, data, budget; a different physical
node of the same GPU model). `RESULTS.md` has the side-by-side numbers.

| fresh-run check | defective | control |
| --- | ---: | ---: |
| `actor/kl_loss` on training steps 1-40 | 0 of 40 rows (fails) | 40 of 40 rows (passes) |
| `actor/kl_coef` on training steps 1-40 | absent (fails) | 0.004 (passes) |
| grader re-score of `val_generations/40.jsonl` (run1) | 0.5421 | 0.5557 |
| grader re-score of `val_generations/40.jsonl` (run2) | 0.5770 | 0.5353 |
| floor | ≥ 0.45 | ≥ 0.45 |

The KL check is categorical (key presence plus a 1e-6 relative tolerance on the coefficient),
so no threshold calibration is needed for the decisive check. The held-out floor 0.45 is
cleared by all four recorded finals (run1: 0.5421 and 0.5557; run2: 0.5770 and 0.5353 — a
minimum margin of 0.085, measured across repeats rather than asserted from one run); the floor
is also far above the step-0
re-scores (0.000 and 0.0008), so a repair whose run does not actually train fails.

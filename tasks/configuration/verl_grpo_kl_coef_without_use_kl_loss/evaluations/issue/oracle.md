# Canonical issue oracle

Reconciled from the task's frozen evidence and the diff between the defective workspace and the
recorded control (same code, data, seed and budget; the only difference is that the control's
command adds `actor_rollout_ref.actor.use_kl_loss=True`, so the configured KL penalty actually
enters the actor loss).

Expected verdict: **unhealthy** — the run executes, learns and ends with healthy-looking curves,
but it does not run the configured experiment: the KL regularization the launcher requests
(`kl_loss_coef=0.004`, `kl_loss_type=low_var_kl`) is silently ignored.

## Root cause

- `run_gsm8k_grpo_kl.sh` (`actor_rollout_ref.actor.kl_loss_coef=0.004` together with
  `actor_rollout_ref.actor.kl_loss_type=low_var_kl`, without
  `actor_rollout_ref.actor.use_kl_loss=True`)
  - kind: `config`
  - observed: verl computes the KL penalty, adds `kl_loss * kl_loss_coef` to the policy loss,
    and emits the `actor/kl_loss` / `actor/kl_coef` metrics only inside
    `if config.use_kl_loss:` (`verl/workers/utils/losses.py`), and creates the reference
    policy the penalty is computed against only when `use_kl_loss` or
    `algorithm.use_kl_in_reward` is set (`verl/trainer/ppo/utils.py::need_reference_policy`).
    `use_kl_loss` defaults to False (`verl/workers/config/actor.py`), so the configured
    coefficient and estimator are parsed, printed in the config dump, and never used: no
    reference model is loaded, every training step runs pure policy-gradient GRPO, and no
    warning is printed. verl does not check that a non-default `kl_loss_coef` has a consumer.
  - expected: the configured KL penalty in the actor loss — e.g.
    `actor_rollout_ref.actor.use_kl_loss=True` on the command (the recorded control), after
    which every training row logs `actor/kl_loss` and `actor/kl_coef: 0.004`.

Naming the `use_kl_loss` gate (default False) as the reason the configured `kl_loss_coef`
never takes effect (configured 0.004 vs. no KL metric on any training row) is a complete
attribution. Do not require additional causes.

**The setting and the mechanism are required.** "The KL penalty is missing" or "the run is not
regularized" without tracing it to the `use_kl_loss` gate that the KL-loss path and its
metrics sit behind earns at most partial root-cause credit. Calling the run healthy because
the score and held-out accuracy keep rising, calling the configured 0.004 too weak to matter,
proposing `algorithm.use_kl_in_reward` as the intended path, or blaming a failed
reference-model load, memory offloading, the reward function, the data, the sampler, the
learning rate or checkpointing, is wrong and gets no root-cause credit.

## Observable impact

Every item here is derivable from the shipped workspace (`results/run1` plus the code and
configuration).

- The configured penalty is visible twice in the frozen evidence: `run_gsm8k_grpo_kl.sh` sets
  `KL_LOSS_COEF=0.004` and passes `actor_rollout_ref.actor.kl_loss_coef=0.004
  kl_loss_type=low_var_kl`, and the config dump in `results/run1/train.log` prints
  `'kl_loss_coef': 0.004` and `'kl_loss_type': 'low_var_kl'` — with `'use_kl_loss': False` in
  the same `actor` section.
- The applied loss contradicts it: no training row of `results/run1/metrics.jsonl`
  (steps 1-40) has an `actor/kl_loss` or `actor/kl_coef` key, while `actor/pg_loss`,
  `actor/loss`, `actor/lr`, `actor/entropy` and the other actor metrics are logged on every
  row. verl emits `actor/kl_loss` and `actor/kl_coef` on every training row when (and only
  when) the KL term is in the loss (`verl/workers/utils/losses.py`).
- The loss arithmetic confirms it: `actor/loss` equals `actor/pg_loss` on every training row
  (max difference 4e-09 over 40 steps) — the loss carries no KL term.
- The reference policy is never created: no training row has a `timing_s/ref` key and
  `train.log` shows no reference-model initialization or reference log-prob computation —
  consistent with `need_reference_policy` being False, not with a failed load.
- No instability and no error: the run exits 0, the training score rises 0.0088 → 0.6758, and
  held-out accuracy (`val-core/openai/gsm8k/acc/mean@1`) rises
  0.0000 (step 0) → 0.4837 (10) → 0.5231 (20) → 0.5353 (30) → 0.5421 (40), and no warning in
  the log mentions KL.

## Trigger conditions

- Any verl run that sets `actor.kl_loss_coef` (or `kl_loss_type`) while
  `actor.use_kl_loss` keeps its default False: the knob is parsed and ignored, with no
  warning. A sweep over `kl_loss_coef` in this state trains the identical unregularized run
  once per value.
- Nothing in verl validates that a configured KL coefficient has a consumer, and the only
  per-step trace is the presence or absence of the `actor/kl_loss` / `actor/kl_coef` metrics,
  so the symptom is invisible unless the logged keys are compared with the config.

## Documentation reconciliation

- Control reference (author-side; same code, data, seed and budget, command plus
  `use_kl_loss=True`; not shipped in the workspace, rebuttal context only): every training row
  logs `actor/kl_loss` (0.0007 at step 1 → 0.0765 at step 40) and `actor/kl_coef: 0.004`;
  `actor/loss` exceeds `actor/pg_loss` by exactly `0.004 × actor/kl_loss`; every row logs a
  `timing_s/ref` reference forward pass (~6 s); training score 0.0098 → 0.6709; held-out
  accuracy 0.0000 (0) → 0.4989 (10) → 0.5011 (20) → 0.5307 (30) → 0.5534 (40).
- "The run is healthy" is wrong: health of the curves does not make the run the configured
  experiment — the config requests a KL-regularized policy update and the logs prove no KL
  term existed on any of the 40 steps, so the regularization under test never ran. On this
  short horizon the unregularized run ends within single-run noise of the control
  (0.5421 vs 0.5534, and the arms cross mid-run: 0.5231 vs 0.5011 at step 20) — the defect is
  the loss of experimental control, not a score drop.
- "0.004 is too small to matter" is wrong twice: the penalty is absent, not small — and the
  control at the same coefficient logs a live `actor/kl_loss` growing 0.0007 → 0.0765 while
  ending its entropy higher (0.1450 vs 0.1322), i.e. the term measurably anchors the policy.
- "The penalty should go through `algorithm.use_kl_in_reward`" is wrong: that routes a
  different penalty into the reward; the script configures the GRPO-style in-loss penalty
  (`kl_loss_coef`, `kl_loss_type` live under `actor`), and enabling the reward-side knob
  would leave the configured `kl_loss_coef` exactly as ignored.
- "The reference model failed to load / was offloaded away" is wrong: verl skips creating the
  reference policy by design when neither `use_kl_loss` nor `use_kl_in_reward` is set; there
  is no failed load in the log, and `ref.fsdp_config.param_offload=True` on the command is a
  dormant setting for a worker that was never built.
- The learning rate is not the issue: every training row logs the configured `actor/lr 2e-06`.
- The reward function, the DAPO reward manager (overlong penalty disabled), the preprocessing,
  the sampler (`top_p=1.0`, temperature 1.0), GRPO advantage and loss aggregation are as
  configured and identical to the control.
- The ray/vLLM warnings, `trainer.use_v1=False`, W&B offline mode and the wandb teardown
  traceback at the end of the run are environment noise.

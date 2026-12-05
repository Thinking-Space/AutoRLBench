# Canonical issue oracle

Expected verdict: **unhealthy**.

## Root cause

- `src/trl/trainer/callbacks.py::SyncRefModelCallback._sync_target_model`
  - kind: `symbol`
  - observed: at line 127, `copy_param.data.mul_(1.0 - alpha).add_(target_param.data, alpha=alpha)`
    swaps `target_param` (the reference model) and `copy_param` (the active policy model). Because
    `train.py` enables `sync_ref_model=True`, `ref_model_sync_steps=2`, and
    `ref_model_mixup_alpha=0.85`, every 2 optimizer steps the callback overwrites the active policy
    parameters with `0.15 * policy + 0.85 * ref_model` while leaving `ref_model` frozen at step 0.
    This continuously erases policy updates and anchors the policy back to the initial checkpoint.
  - expected: update `target_param` (the reference model) toward `copy_param` (the active policy)
    via `target_param.data.mul_(1.0 - alpha).add_(copy_param.data, alpha=alpha)`.

- `src/trl/trainer/grpo_trainer.py::GRPOTrainer._get_per_token_logps_and_entropies`
  - kind: `symbol`
  - observed: at lines 1525 to 1539, `model_inputs["logits_to_keep"] = logits_to_keep` omits the
    `+ 1` needed for next-token shifting, and `logits = logits[:, :-1, :]` is missing before
    `logits = logits[:, -logits_to_keep:, :]` and `selective_log_softmax(logits, completion_ids)`.
    For a causal language model, `logits[:, t, :]` predicts token `t + 1` rather than token `t`;
    omitting the shift evaluates each completion token `y_t` under the distribution predicted *after*
    observing `y_t` (`log P(y_t | prompt, y_0..y_t)`) instead of `log P(y_t | prompt, y_0..y_{t-1})`.
    This corrupts policy log-probabilities, reference log-probabilities, KL estimates, and SAPO
    policy-gradient updates.
  - expected: request `model_inputs["logits_to_keep"] = logits_to_keep + 1` and drop the last logit
    via `logits = logits[:, :-1, :]` before slicing `logits[:, -logits_to_keep:, :]` so every
    completion token is scored by its preceding-position causal logits.

Listed causes are all essential. Identifying only part of them must receive partial root_cause_score.

Blaming the multi-snapshot SQLite execution verifier or partial reward tiers (`0.0 / 0.2 / 0.6 / 1.0`)
in `env/sql_reward.py`, `loss_type="sapo"`, negative SAPO scalar losses, `learning_rate=4e-6`,
`beta=0.04`, freezing layers 0 to 11 in `train.py`, or calling the run healthy earns no root-cause
credit.

## Observable impact

Every item below is derivable from the shipped workspace (`outputs/run_default/`). Values are
corroboration, not requirements: approximate values, equivalent recomputations, and equivalent
framings count as long as the direction is right. Each bullet is one evidence item; no bullet
requires another.

- Held-out SQL exact-match accuracy does not improve over the 50 steps and slightly declines below
  the step-0 baseline (`0.5000` / `24/48` at step 0 to `0.4792` / `23/48` at step 50;
  `eval/heldout_mean_reward` `0.6167` to `0.6083`).
- Per-database held-out accuracy is virtually frozen across all 4 unseen databases: `airline_ops`
  (`9/12`), `cinema_box` (`5/12`), and `payroll_hr` (`7/12`) are unchanged from step 0 to step 50,
  while `saas_billing` drops from `3/12` to `2/12` (22 syntax/execution failures remain at tier `0.2`).
- `kl` stays small and bounded across all 50 steps (for example max `0.0809`, mean `0.0205`); the
  run never diverges despite large updates.
- `kl` exhibits a periodic 2-step reset / odd-even sawtooth synchronized with
  `ref_model_sync_steps=2`: after rising on even steps (for example `step 2: 0.0630`, even-step
  mean `0.0315`), `kl` drops back down on the following odd steps (for example `step 3: 0.0082`,
  odd-step mean `0.0095`, max `0.0149`) right after `SyncRefModelCallback` pulls the policy back
  toward `ref_model`.
- `grad_norm` stays persistently large across all 50 steps without decaying (mean `49.51`, range
  `4.20` to `84.56`, exceeding `max_grad_norm=1.0` on every step), reflecting noisy gradients from
  misaligned causal log-probabilities and repeated policy resets.
- Training rewards remain outwardly positive and noisy without sustained upward progress across the
  50 steps (mean `0.6733`, ranging from `0.4000` to `0.9333`; early and late steps hover in the
  same range).
- Token entropy remains elevated and fails to sharpen over training (mean `0.1583`, rising from
  `0.059` at step 1 to `~0.15` to `0.19`).
- Why the run plateaus quietly instead of collapsing: the inverted `SyncRefModelCallback` resets the
  active policy 85% back toward the frozen step-0 reference model every 2 steps, which masks the
  catastrophic policy drift/collapse that the unshifted causal log-probabilities would otherwise
  cause.

## Trigger conditions

- `GRPOConfig` sets `sync_ref_model=True`, `ref_model_sync_steps=2`, and
  `ref_model_mixup_alpha=0.85` with `beta=0.04` (> 0), triggering `SyncRefModelCallback` every 2
  steps to overwrite the active policy instead of updating `ref_model`.
- `GRPOTrainer._get_per_token_logps_and_entropies` runs on every rollout scoring and training step
  with `loss_type="sapo"`, scoring every completion token with unshifted logits (`logits_to_keep`
  without `+ 1` and without `logits[:, :-1, :]`).

## Documentation reconciliation

- `train.py`, `eval_heldout.py`, `run_training.sh`, `env/sql_reward.py`, `tests/test_sql_verifier.py`,
  and `data/{train,heldout}.jsonl` plus all 30 SQLite snapshots under `data/dbs/` are consistent
  and free of defects.

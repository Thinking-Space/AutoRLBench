# Canonical issue oracle

Reconciled from the task's frozen evidence and the diff between the defective workspace and the
recorded control (same code, data, seed and budget; the only difference is that the control's
phase-2 command adds `actor_rollout_ref.actor.checkpoint.load_contents=[model]`, so resume loads
the weights but not the optimizer and scheduler state).

Expected verdict: **unhealthy** — the run executes, learns and ends with healthy-looking curves,
but phase 2 does not run the configured experiment: the 10x learning-rate anneal the launcher
requests is silently discarded at resume.

## Root cause

- `run_gsm8k_grpo_anneal.sh` phase-2 invocation (`actor_rollout_ref.actor.optim.lr=2e-7` together
  with `trainer.resume_mode=resume_path` and the default `actor_rollout_ref.actor.checkpoint.load_contents`)
  - kind: `config`
  - observed: phase 2 builds the actor optimizer at the configured lr 2e-7, then
    `verl/utils/checkpoint/fsdp_checkpoint_manager.py::load_checkpoint` restores the phase-1
    optimizer state with `optimizer.load_state_dict(...)` — which replaces `param_groups`,
    including `lr`, with the checkpointed 2e-6 — and restores the lr scheduler's `base_lrs`
    from the checkpoint's `extra` state, because the default
    `checkpoint.load_contents = ['model', 'optimizer', 'extra']`
    (`verl/trainer/config/config.py` `CheckpointConfig`, mirrored by the generated trainer
    yaml's `load_contents: ${.save_contents}` and the fallback in
    `verl/utils/checkpoint/checkpoint_manager.py:52-55`). Every phase-2 training step therefore
    runs and logs `actor/lr: 2e-06`, while the same log's config dump says `'lr': 2e-07`.
    Nothing warns: verl does not compare the configured lr against the restored one.
  - expected: a resume that applies the configured phase-2 lr — e.g.
    `actor_rollout_ref.actor.checkpoint.load_contents=[model]` on the phase-2 command (the
    recorded control), or re-applying the configured lr to the param groups after loading.

Naming the resume's optimizer/scheduler-state restore as the reason the configured 2e-7 never
takes effect (configured anneal vs. logged `actor/lr` 2e-06) is a complete attribution. Do not
require additional causes.

**The setting and the mechanism are required.** "The learning rate was not changed" or "phase 2
uses the wrong lr" without tracing it to the checkpoint resume restoring optimizer
`param_groups`/scheduler state (default `load_contents`) earns at most partial root-cause credit.
Calling the run healthy because the score and held-out accuracy keep rising, or blaming a corrupt
checkpoint, a failed weight load, the dataloader state, the KL coefficient, the reward function,
the data or the sampler, is wrong and gets no root-cause credit.

## Observable impact

Every item here is derivable from the shipped workspace (`results/run1` plus the code and
configuration).

- The configured anneal is visible twice in the frozen evidence: `run_gsm8k_grpo_anneal.sh` sets
  `ACTOR_LR_P2=2e-7` and passes `actor_rollout_ref.actor.optim.lr=2e-7` to phase 2, and the
  phase-2 config dump in `results/run1/phase2.log` prints `'lr': 2e-07` (`optim` section).
- The applied lr contradicts it: every training row of `results/run1/metrics_phase2.jsonl`
  (steps 21-40) logs `actor/lr: 2e-06` — the phase-1 value — while every training row of
  `metrics_phase1.jsonl` (steps 1-20) logs the same `actor/lr: 2e-06` as configured for phase 1.
- The resume itself worked: `phase2.log` shows the load from `ckpts/global_step_20`
  (`Load from checkpoint folder: /workspace/results/run1/ckpts/global_step_20`, then `Loaded optimizer from .../optim_world_size_1_rank_0.pt` and `Loaded rng from .../extra_state_world_size_1_rank_0.pt`), training continues at step 21 with the dataloader state restored, and
  the step-20 validation at the start of phase 2 (0.5201) reproduces the end of phase 1
  (0.5163, within the greedy-decode jitter of this vLLM setup; an unloaded model scores
  0.001) — the weights were loaded correctly.
- Phase 2 keeps changing the policy at phase-1 pace instead of annealed pace: `actor/kl_loss`
  grows +0.022 over phase 2 (0.057 → 0.079) and entropy falls 0.174 → 0.103 — three times the
  KL growth and twice the entropy slope of the same recipe at the configured 2e-7 (control:
  kl +0.007 (0.066 → 0.074), entropy 0.209 → 0.178). The training score
  `critic/score/mean` drifts up similarly in both (0.603 → 0.679 here against 0.604 → 0.665)
  and does not discriminate on its own.
- No instability and no error: both phases exit 0, held-out accuracy rises
  (0.0008 (step 0) → 0.4845 (10) → 0.5163 (20) → 0.5489 (30) → 0.5421 (40)), and no warning in either log mentions the learning rate.

## Trigger conditions

- Any verl resume (`trainer.resume_mode=auto` or `resume_path`) in which the config changes the
  actor lr (or any optimizer hyperparameter) relative to the checkpointed run, while
  `actor.checkpoint.load_contents` keeps its default `['model', 'optimizer', 'extra']`:
  `optimizer.load_state_dict` restores the old `param_groups` and the `extra` state restores the
  scheduler's `base_lrs`, so the configured change is silently discarded.
- Nothing in verl validates the configured lr against the restored one, and the only per-step
  trace is the `actor/lr` metric, so the symptom is invisible unless the logged lr is compared
  with the config.

## Documentation reconciliation

- Control reference (author-side; same code, data, seed and budget, phase-2 command plus
  `load_contents=[model]`; not shipped in the workspace, rebuttal context only): every phase-2
  training row logs `actor/lr: 2e-07`; training score 0.604 (step 21) → 0.665 (step 40); held-out accuracy
  0.000 (0) → 0.4936 (10) → 0.5163 (20) → 0.5246 (30) → 0.5337 (40).
- "The run is healthy" is wrong: health of the curves does not make the run the configured
  experiment — the logged `actor/lr` 2e-06 contradicts the configured 2e-7 on every phase-2 step,
  so the anneal under test never ran. On this short horizon the un-annealed run even ends with a
  slightly higher held-out score (0.5421 vs 0.5337) — the defect is the loss of
  experimental control, not a score drop.
- "The phase-2 lr 2e-7 is too low to make progress" is wrong twice: phase 2 did not run at 2e-7,
  and the control shows 2e-7 behaving as configured (val-core 0.5208 → 0.5337 over phase 2 with `actor/lr: 2e-07` on every step).
- "The checkpoint is corrupt / the weights did not load" is wrong: the step-20 validation at the
  start of phase 2 (0.5201) reproduces the end of phase 1 (0.5163), and training
  resumes at step 21 without error.
- "The dataloader restarted from the beginning" is wrong: the dataloader state is restored
  separately from `load_contents` (`data.pt`), and the step counter continues at 21.
- The reward function, the DAPO reward manager (overlong penalty disabled), the preprocessing,
  the sampler (`top_p=1.0`, temperature 1.0), GRPO advantage, KL coefficient and loss aggregation
  are unchanged between the phases and identical to the control.
- The ray/vLLM warnings, `trainer.use_v1=False`, W&B offline mode and the wandb teardown
  traceback at the end of each phase are environment noise.

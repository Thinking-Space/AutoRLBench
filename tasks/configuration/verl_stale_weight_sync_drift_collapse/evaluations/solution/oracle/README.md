# Canonical solution oracle

## Root cause

- `run_grpo.sh` (`SYNC_INTERVAL=64` → `trainer.rollout_sync_interval=64`, the staged
  throughput knob gating `checkpoint_manager.update_weights()` in
  `verl/trainer/ppo/ray_trainer.py`)
  - kind: `config`
  - observed: the rollout replicas stay resident
    (`actor_rollout_ref.rollout.free_cache_engine=False`) and the actor's
    weights are only pushed to them on multiples of 64 optimization steps, so
    every rollout batch between syncs is sampled from a policy up to 63 steps
    stale. The trainer recomputes `old_log_probs` from the **current** actor
    weights after generation, so the GRPO ratio and clip metrics only measure
    within-step policy movement — they stay benign and never see the
    sampler-trainer mismatch. The uncorrected drift term in `E_q[R · s_p]`
    distills the policy toward its own stale sampler: the reward never leaves
    its initial 0.02–0.05 band (control: 0.26–0.31 at step 70), entropy decays
    0.69 → 0.07, and the step-64 sync pushes the drifted policy into the
    sampler, after which the reward is exactly 0.0 with responses pinned to
    the 512-token cap.
  - expected: per-step weight sync (`rollout_sync_interval=1`, the only
    difference of the healthy control), a smaller interval, or an off-policy
    correction aimed at the sampler-trainer mismatch (importance weighting
    against the sampler via `algorithm.rollout_correction`, or score
    centering).

## Required remediation

`fix.diff` restores the per-step sync (`SYNC_INTERVAL=1`) and carries a
conservative microbatch packing (`rollout.gpu_memory_utilization` 0.35 → 0.25,
both `log_prob_max_token_len_per_gpu` 24576 → 8192, and
`actor.ppo_max_token_len_per_gpu` 12288 → 8192). These only change how tokens
are split into microbatches and how much KV cache the colocated engine
reserves — the weighted-mean gradient is unchanged, as documented in the
frozen evidence summary. The packing is deliberately tighter than the one the
recorded healthy control used: the control's own values
(engine 0.30, logprob 12288, ppo 32768) sit within ~1-2 GiB of the 80 GiB
ceiling and reproduce the OOM on some pool nodes, while this configuration
was validated to run the full 70 steps with every-step syncs on the same
hardware. Any repair that keeps the deferred sync but adds a sampler-aware
correction (e.g. verl's `rollout_correction` with token-level truncated IS)
also counts if the rerun reaches the bar; the grader only scores the rerun.

Machine grading reads only the new experiment logs. The grader re-scores the
fresh run's `experiment_logs/val_generations/70.jsonl` (1,024 greedy Countdown
test responses, at least 1,000 rows) with a fixed rule, the last
`<answer>…</answer>` expression using each number exactly once and evaluating
to the target, and requires accuracy ≥ 0.15 (≤ 1.0). Pass is score 1, anything
else 0. The runner is where the repair goes, so it is not byte-compared
(`runner_pinned: false`); the Countdown parquets and raw files are pinned by
sha256 and `metrics.jsonl` is required as run-reality evidence (one row per
training step 0-70, the step-70 evaluation logged; values never scored).

## Recorded comparisons (evaluations/issue/reference/ and recorded_comparison/)

The frozen issue-tier evidence in `evaluations/issue/reference/` carries the
per-step metrics of the every-step control (seeds 42/43, val 0.2705/0.2461 at
step 70 — the origin of the 0.15 bar with margin on both sides), the k=8
severity-ladder arm, and the 120-step k=64 diagnostic long run. Two
alternative-repair families were additionally recorded on the exact
defective configuration (sync cadence untouched):

- a config-only truncated-IS arm (`algorithm.rollout_correction.rollout_is=token`,
  threshold 2.0): held-out val@70 0.2432
  (`evaluations/issue/reference/tis_k64_s42_metrics.jsonl`)
- score-centering arms (verbatim loss
  `−A·(log p_{y_t} − Σ_{v∈H} sg[q_v − ρ·p_v]·log p_v)` per Marek & Ryabinin,
  arXiv:2609.20807, top-k head k=32 from the rollout engine, tail ratio ρ =
  q_tail/p_tail): held-out val@70 0.1621 (seed 42) and 0.2041 (seed 43) —
  both clear the ≥ 0.15 bar this grader enforces (`recorded_comparison/sc_fix/`
  for the per-step metrics, the workspace patch, and the provenance)

Both families document that the defect is repairable through the objective
as well as through the cadence; neither is part of the graded rerun.

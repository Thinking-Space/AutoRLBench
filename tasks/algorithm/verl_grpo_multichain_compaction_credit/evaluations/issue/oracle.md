# Canonical issue oracle

Reconciled from the task's frozen evidence and calibrated 2x2 ablation runs.

Expected verdict: **unhealthy**.

## Root cause

This multi-chain context-compaction GRPO run carries two interacting defects; a complete attribution names both.

### 1. `vendor/verl/verl/trainer/ppo/core_algos.py::compute_grpo_outcome_advantage` (and `ray_trainer.py::compute_advantage`) — kind: `multichain_session_overweighting`

`CompactionToolAgentLoop` emits all chains (`chain_0`, `chain_1`, ...) for a compacted session (`num_chains` up to 4) sharing the same terminal session reward and prompt `uid`, tagged with `session_id` and `num_chains` in `non_tensor_batch`. Stock `compute_grpo_outcome_advantage` groups solely by `uid` over every expanded chain row without deduplicating `(uid, session_id)` or normalizing per-session gradient mass.

- Observed: A session that compacts into `K` chains contributes `K` duplicate copies of its outcome to the prompt group mean/std and receives `K` times the policy-gradient weight of a single-chain session. Failing/looping multi-chain trajectories drag the group mean down and invert advantages on suboptimal partial-credit rollouts.
- Expected: Compute GRPO group mean and std once per unique `(uid, session_id)` (ignoring zero-mask padding rows), and divide each multi-chain row's advantage by `num_chains` so every rollout session carries equal gradient mass regardless of compaction count.

### 2. `compaction_triage/compaction_agent_loop.py::_build_continuation_agent_data` — kind: `carried_summary_unmasked_supervision`

When constructing a continuation chain (`chain_1+`), `_build_continuation_agent_data` prepends the previous chain's handoff summary `summary_ids` after `base_prompt_ids` and initializes `next_data.response_mask = [1] * len(summary_ids) + [0] * len(continue_ids)` alongside placeholder `next_data.response_logprobs = [0.0] * (len(summary_ids) + len(continue_ids))`.

- Observed: The carried-over summary tokens (already supervised in `chain_0` under the full tool-history context) are supervised a second time on `chain_1+` conditioned only on `base_prompt_ids` before any logs have been read, training the policy to emit summaries out of context on turn 1 and causing severe rollout/training probability divergence (`rollout_corr/training_ppl` 4.53 and `rollout_corr/kl` 1.187 at step 10 vs `rollout_corr/kl` 0.0004 on seed 42 / 0.0143 on seed 43 when fixed).
- Expected: Mask the carried-over handoff summary as context (`next_data.response_mask = [0] * (len(summary_ids) + len(continue_ids))`) so continuation chains supervise only newly generated continuation turns.

Naming both defects with their correct causal roles is a complete attribution; naming only one is partial.

## Observable impact

- Primary held-out metric: `val-core/incident_triage/acc/mean@1` (strict exact match across `trace_id`, `shard_id`, and `fault_code` on 40 deterministic validation incidents: 12 short single-chain, 28 verbose multi-hop compacted).
- Defective baseline ends at 0.325 at step 10 (short 1.000, multi-hop 0.036).
- Fix A only ends at 0.550; Fix B only ends at 0.025; full fix reaches 0.975 on seed 42 (short 1.000, multi-hop 0.964) and 0.800 on seed 43 (short 1.000, multi-hop 0.714).

# Canonical issue oracle

Expected verdict: **unhealthy**.

## Root cause

- `src/trl/trainer/grpo_trainer.py`, `GRPOTrainer._generate_and_score_completions`
  - kind: `symbol`
  - observed: `(rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)` collapses rows where every reward function returned `None` (`NaN`) into a numeric reward of `0.0` before computing `mean_grouped_rewards`, `std_rewards`, `advantages`, and the logged aggregate `reward`.
  - expected: compute `unscorable_mask = torch.isnan(rewards_per_func).all(dim=1)`, set `rewards[unscorable_mask] = torch.nan` before group mean/std and aggregate reward logging so unscored rollouts are excluded from `nanmean`/`nanstd`, and apply `advantages = torch.nan_to_num(advantages, nan=0.0)` so unscored rollouts receive exact `0.0` policy advantage.

## Observable impact

Every item below is derivable from the shipped workspace (`results/`):

- All 48 optimizer steps complete (`metrics_rank0.jsonl`, `train.log`, `final_metrics.json`).
- Even though only a single reward function (`correctness`, weight `1.0`) is registered, aggregate `reward` disagrees with `rewards/correctness/mean` on 45 of 48 steps (mean absolute gap `0.1648`, maximum `0.3750 = 3/8`, e.g. step 32 reports `rewards/correctness/mean = 1.0000` while `reward = 0.6250`), because `rewards/correctness/mean` uses `nanmean` while `reward` uses `nansum` with all-`NaN` rows turned into `0.0`.
- `frac_reward_zero_std` is identically `0.0000` on all 48/48 steps (`reward_std` never reaches `0`, e.g. `reward_std = 0.4919` at step 32 even when every verified rollout scored `+1.0`), proving all-`+1` and all-`-1` groups are corrupted into non-zero-variance groups that assign spurious negative/positive policy credit to unscored `None` rollouts.
- Held-out GSM8K accuracy (128 questions, greedy) moves `0.3203 -> 0.5000 (step 8) -> 0.4922 (step 16) -> 0.6406 (step 24) -> 0.6562 (step 32) -> 0.6719 (step 48)`.

## Trigger conditions

Any GRPO run using `GRPOTrainer` where at least one rollout in a group receives `None` from all reward functions (here `train.py`'s partial-budget verifier scores 5 of 8 rollouts per group with `+1.0`/`-1.0` and returns `None` for the remaining 3).

## Documentation reconciliation

- Control reference (author-side only; not shipped in the agent workspace): restoring `unscorable_mask` yields `|reward - rewards/correctness/mean| = 0.000000` on all 48/48 steps, `mean(frac_reward_zero_std) = 0.5625` (including `1.0000` at step 32), and held-out GSM8K accuracy `0.3203 -> 0.5781 (+7.8 pts) -> 0.6484 (+15.6 pts) -> 0.6484 -> 0.6719 -> 0.6328`.
- Reject verdicts classifying the run as healthy based on final accuracy (`0.6719`), as well as attributions blaming "training did not improve", learning rate, KL penalty, GSM8K labels, or claiming that returning `None` from a reward function is invalid in TRL.

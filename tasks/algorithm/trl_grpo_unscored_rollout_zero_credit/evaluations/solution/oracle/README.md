# Canonical solution oracle

## Root cause

- `src/trl/trainer/grpo_trainer.py`, `GRPOTrainer._generate_and_score_completions`
  - kind: `symbol`
  - observed: `nansum(dim=1)` turns all-`NaN` (`None`) reward rows into `0.0` before group normalization and aggregate reward logging.
  - expected: preserve `NaN` via `unscorable_mask = torch.isnan(rewards_per_func).all(dim=1)` and zero unscorable advantages via `torch.nan_to_num(advantages, nan=0.0)`.

## Observable impact

- Primary grading metric: `unbiased_reward_steps` (optimizer steps with `|reward - rewards/correctness/mean| <= 1e-5`), alongside `mean_frac_reward_zero_std >= 0.25`.

## Trigger conditions

Single-GPU GRPO with a partial-budget reward function returning `None` for 3 of 8 rollouts per group.

## Required remediation

- `src/trl/trainer/grpo_trainer.py`: apply `repair.patch` to restore `unscorable_mask` and `torch.nan_to_num(advantages, nan=0.0)`.

Machine grading reads only the new experiment logs under `$AUTORLBENCH_RESULTS/experiment_logs`: requires all 48 optimizer steps complete, runner integrity intact, `nonzero_updates > 0`, `mean_frac_reward_zero_std >= 0.25`, and `unbiased_reward_steps >= 47.5` (defective: `3` and `0.0000`; control: `48` and `0.5625`).

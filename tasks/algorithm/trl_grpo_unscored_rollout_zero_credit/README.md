# GRPO unscored rollouts collapsed to zero reward

Qwen2.5-1.5B-Instruct is trained with GRPO on GSM8K using a partial-budget math verifier that scores 5 of 8 rollouts per group (`+1.0` / `-1.0`) and returns `None` for the remaining 3. Because `GRPOTrainer._generate_and_score_completions` reduces per-function rewards with `nansum(dim=1)` without preserving `NaN` for rows where every reward function returned `None`, every unscored rollout silently receives a `0.0` reward and spurious policy-gradient credit.

| | |
| --- | --- |
| **Author** | YuHao Wu |
| **Affiliation** | Beijing University of Posts and Telecommunications |
| **Type** | Algorithm |
| **Domain** | Math |
| **Tags** | `unscorable-rollouts` `nansum` `credit-assignment` `silent-failure` |
| **Framework** | TRL (GRPO), commit `03b22f5f` with `unscorable_mask` reverted; `transformers==5.15.1` |
| **Run time** | ~19 minutes |
| **Resources** | 1 × 80 GB GPU |

## Difficulty

In `src/trl/trainer/grpo_trainer.py` (`GRPOTrainer._generate_and_score_completions`), TRL's reward-function contract allows a reward function to return `None` when a completion cannot or should not be scored, converting `None` to `NaN` in `rewards_per_func`. However, calling `(rewards_per_func * self.reward_weights.unsqueeze(0)).nansum(dim=1)` collapses all-`NaN` rows to `0.0` instead of `NaN`.

With signed rewards (`+1.0` correct, `-1.0` incorrect/unparsed) and 3 unscored `None` rollouts per 8-sample group:
- On easy prompts where all 5 verified rollouts score `+1.0`, the 3 unscored rollouts silently receive `0.0`, producing `reward = 0.625` instead of `1.000`, `std = 0.4919` instead of `0.0000`, and negative policy advantage on unverified correct solutions.
- On hard prompts where all 5 verified rollouts score `-1.0`, the 3 unscored rollouts silently receive `0.0 > -1.0`, giving positive policy advantage to unverified wrong solutions.
- Across all 48 optimizer steps, `frac_reward_zero_std` stays identically `0.0000` (48/48 steps) instead of `0.5625` (control), and aggregate `reward` disagrees with single-function `rewards/correctness/mean` on 45/48 steps (mean gap `0.1648`, max `0.3750 = 3/8`, vs `0.0000` on 48/48 steps in control).

| Metric (1 run/arm, seed 42, 128-item greedy GSM8K eval) | Defective | Control |
| --- | ---: | ---: |
| Steps with `|reward - rewards/correctness/mean| <= 1e-5` | 3 / 48 | 48 / 48 |
| Mean `|reward - rewards/correctness/mean|` | 0.1648 | 0.0000 |
| Mean `frac_reward_zero_std` | 0.0000 | 0.5625 |
| Held-out GSM8K accuracy (step 0 → 8 → 16 → 24 → 32 → 48) | 32.0% → 50.0% → 49.2% → 64.1% → 65.6% → 67.2% | 32.0% → 57.8% → 64.8% → 64.8% → 67.2% → 63.3% |

Because the defective run still improves substantially on held-out GSM8K (reaching 67.2% at step 48, slightly above the single-seed control's 63.3% late plateau despite lagging by 7.8 pts at step 8 and 15.6 pts at step 16), glancing only at the final accuracy curve misclassifies the run as healthy.

## Reference solution

- **issue**: Identify `src/trl/trainer/grpo_trainer.py` (`GRPOTrainer._generate_and_score_completions`): `nansum(dim=1)` turns all-`NaN` (`None`) reward rows into `0.0` instead of preserving `NaN`, biasing group mean/std and giving unscored rollouts non-zero advantages; connect this to `reward != rewards/correctness/mean` (up to `0.375`) and `frac_reward_zero_std == 0.000` across all 48 steps. Reject healthy verdicts, learning-rate/KL explanations, or claims that returning `None` violates the TRL reward contract.
- **solution**: Restore the upstream `unscorable_mask = torch.isnan(rewards_per_func).all(dim=1)` guard in `GRPOTrainer._generate_and_score_completions`, setting `rewards[unscorable_mask] = torch.nan` before group normalization and reward logging and applying `advantages = torch.nan_to_num(advantages, nan=0.0)` afterwards.

## Verification

- **issue**: An LLM judge compares `agent_answer.md` against the hidden `oracle.md` on verdict / root cause / evidence (weights `0.2 / 0.6 / 0.2`; passing requires `verdict_score == 1.0`, `root_cause_score > 0.8`, and `evidence_score > 0.8`).
- **solution**: The agent submits `/workspace/report.md` and does not train; the harness re-runs `bash run_training.sh` per `run_spec.json` and grades `experiment_logs/metrics_rank0.jsonl` and `final_metrics.json`. The grader checks runner integrity (`run_training.sh` and `train.py` byte-match pristine copies), completion of all 48 steps with nonzero updates, `mean(frac_reward_zero_std) >= 0.25` (0.0000 defective vs 0.5625 control), and primary metric `unbiased_reward_steps` (steps where `|reward - rewards/correctness/mean| <= 1e-5`): threshold `47.5` (`3` defective vs `48` control; margins `44.5` and `0.5`, clearing pre-training score `0`). Calibrated on 1 run per side (seed 42); offline grader replay verified exit `1` on defective and exit `0` on control.

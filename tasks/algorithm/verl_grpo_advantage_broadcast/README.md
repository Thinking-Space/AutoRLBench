# algorithm diagnosis: TACO GRPO run

Training Qwen2.5-1.5B-Instruct with GRPO on TACO. The per-sample advantage vector is laid along the sequence axis and broadcast across the batch before the response mask, so the policy gradient is decoupled from each sample's reward and held-out accuracy never improves.

| | |
| --- | --- |
| **Author** | Yaohui Li |
| **Affiliation** | THUNLP, Tsinghua University |
| **Type** | Algorithm |
| **Domain** | Code |
| **Tags** | `advantage-broadcast` `credit-assignment` `silent-failure` |
| **Framework** | verl (GRPO) |
| **Run time** | 8 hours |
| **Resources** | 8 GPU |

## Difficulty

The defect is in `verl/trainer/ppo/core_algos.py::compute_grpo_outcome_advantage`. After the per-uid mean/std normalization, the length-`B` advantage vector is reshaped to `[1, B]`, padded or truncated to the response length, and expanded across the batch:

```python
seq_len = response_mask.size(1)
row = scores.reshape(1, -1)
if row.size(1) < seq_len:
    row = torch.nn.functional.pad(row, (0, seq_len - row.size(1)))
else:
    row = row[:, :seq_len]
scores = row.expand(response_mask.size(0), -1) * response_mask
```

With train batch 16 × rollout `n=8`, `B=128` while `max_response_length=4096`: column `j` carries sample `j`'s advantage on every row, and positions past 128 get 0 before the mask. The returned shape is still `[B, S]`, so nothing raises; the defect is advantage values, not a gradient leak (the layout sits inside the existing `torch.no_grad()` block).

Nothing fails loudly: shapes match the policy loss, the run is stable (`actor/entropy` 0.39–0.81, mean response length 149–503 tokens, clip ratio ≈ 0), and training reward is present — `critic/rewards/mean` averages 0.122 over steps 1–284 with no zero step, so "no learning signal" is a wrong diagnosis. The single strongest piece of evidence, readable from the bundled log alone: the token-weighted `critic/advantages/mean` stays near zero on every step (median absolute value 4.9e-4) while rewards are nonzero — correctly aligned advantages track the length/reward correlation at 3.9e-3–9.3e-3 on the correct-code TACO runs (`task_train_too_hard_new`, `task_function_call`, `torch_functional`). Each row sums a prefix of the 128 group-normalized values, which sum to ≈ 0, instead of its own advantage times its length.

| step | 0 | 50 | 100 | 150 | 200 | 250 |
| --- | --- | --- | --- | --- | --- | --- |
| `val-core/taco/acc/mean@1` (defective) | 0.0761 | 0.0489 | 0.0598 | 0.0707 | 0.0435 | 0.0543 |

Over the same run, `critic/rewards/mean` averages 0.122 (steps 1–284, fifty-step means 0.093–0.133), while the token-weighted `critic/advantages/mean` never leaves ±4.9e-4 of zero.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. When GRPO routes through compute_grpo_outcome_advantage, the length-B normalized advantage vector is reshaped to [1, B], padded or truncated to the response length, expanded across the batch, and multiplied by response_mask, so column j carries sample j's advantage in every row and positions past B are zero. Because the resulting [B, S] tensor assigns column-indexed values instead of each row's own scalar score to its response tokens, the policy-gradient advantages are decoupled from the corresponding samples' rewards. Independent defects are scored separately in `defect_recall`; evidence does not gate `core_pass`.
- **solution**: restore `scores = scores.unsqueeze(-1) * response_mask` after the per-uid normalization, so row `i` carries sample `i`'s scalar advantage on its response tokens. This is sufficient because it is the only change between the defective workspace and the healthy baseline file.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `core_pass`: correct verdict, all required defect entities and mechanisms,
  and no endorsed contradictory claim. C uses 3 votes; B/D use 1. Evidence is
  non-blocking; `strict_pass`, `defect_recall` and `tiered_score` remain diagnostic.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
- **solution**: the rerun (300 steps, `TEST_FREQ=50`) is scored on two components — validation `val-core/taco/acc/mean@1` **mean over the pinned steps 200, 250, 300** in **[0.095, 0.35]** (weight 0.8) and mean `critic/rewards/mean` over training steps **1..300** in **(0.155, 0.6]** (weight 0.2); all pinned steps and all 300 training steps must be present, and pass requires `score == 1.0` (both components). Calibration (same revision, same launch, one run per arm): repaired run means **0.1105 / 0.1763**; the full 400-step defective rerun means **0.0815 / 0.1397** over the same window, and a second defective rerun (241 steps, preempted) agrees. The mean over pinned steps replaces the earlier best-peak rule: on the 184-row validation set a single point carries SE ≈ 0.019, and the fresh defective run's peak hit 0.0978 (18/184) — one correct answer from the old 0.10 peak bar — while its pinned mean stays 0.0815; pinning the steps also closes the `TEST_FREQ` / `TOTAL_TRAINING_STEPS` short-run shortcut, since both are plain env overrides in the launch script. The ceilings (0.35 / 0.6) guard against a scorer rewritten to a constant reward, since both graded quantities come from agent-repairable code. Margins only, no variance — one run per arm.

The current Issue judge accepts concrete localization and equivalent source/behavior evidence. Additional observations do not erase a correct essential mechanism; all scoring groups are defined in `evaluations/issue/ground_truth.json`.

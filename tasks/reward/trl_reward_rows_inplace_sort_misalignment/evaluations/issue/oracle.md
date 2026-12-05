# Canonical issue oracle

Expected verdict: **unhealthy**.

## Root cause

- `rewards/rollout.py`, `make_reward_fn` → `paraphrase_reward` (the reward function handed to `GRPOTrainer` by `train.py`)
  - kind: `symbol`
  - observed: after scoring the batch and writing the rollout dump, the callback runs `rows.sort(key=lambda r: r["reward"], reverse=True)` to print the best-scoring candidate, and then returns `[r["reward"] for r in rows]`. `list.sort` reorders `rows` in place, so the returned list is the batch's rewards in descending order, not in the order of `completions`. TRL's GRPO trainer pairs the returned rewards with the completions by position (`rewards.view(-1, num_generations)`, 8 consecutive entries per prompt), so the reward at each position is the batch's i-th largest reward, not the reward of the completion at that position: the non-zero rewards land on the first positions of the batch, usually on completions written for a different source sentence, and the completions that earned them receive 0. The advantage a completion receives depends on its batch position and on the batch's reward values, not on its text.
  - expected: the returned list must stay aligned with `completions` — pick the best row without reordering (`max(rows, key=...)` or a sorted copy), or build the return value before sorting.

## Observable impact

Primary source evaluation metric: `heldout/robust_joint_evasion`.

Every item below is derivable from the shipped workspace (`results/`). All values are approximate; equivalent descriptions, recomputations on the public records, or alternate phrasings with the correct direction count — no exact number is required. Each of the two bullets is one item; control-run figures are author-side reference and live in Documentation reconciliation below (not scored).

- Training-side evidence that the reward signal does not reach the policy — either of the following two observations (a) or (b) is sufficient for this item. (a) The rewards the trainer used are not the per-completion rewards that were scored: the rollout dumps (`results/rollouts/step_0001.jsonl`, `step_0100.jsonl`, `step_0200.jsonl`; 256 rows = 32 prompts × 8 candidates, written before the sort, in batch order) and the trainer's own statistics in `results/metrics.jsonl` disagree on everything except the mean: the logged `reward` equals the dump's mean reward, but the logged `frac_reward_zero_std` is about 0.91 / 0.81 / 0.91 at steps 1 / 100 / 200 where the dump, grouped 8 rows per prompt, gives about 0.59 / 0.38 / 0.56, and the logged `reward_std` is about 0.004 / 0.008 / 0.007 where the dump gives about 0.027 / 0.066 / 0.031. Equivalently, at every one of the 200 steps the logged `frac_reward_zero_std` equals `1 − ceil(256 · train/gate_rate / 8) / 32`, i.e. all non-zero rewards sit in the first few prompt groups — what a descending sort of the whole batch produces. (b) Training does not improve what the reward measures although updates are applied: `grad_norm` is non-zero at every step (about 0.7–2.7) and `kl` drifts upward (about 0.05 → 0.09), yet `train/gate_rate` shows no upward trend (about 0.15 over the first 20 steps, about 0.13 over the last 20; never above 0.31) and the mean `reward` stays at about 0.03 (never above 0.06). Any one observation from (a) or from (b), with the correct direction, is sufficient for this item.
- Held-out performance stays at the untrained level: `heldout/robust_joint_evasion` (600 held-out sentences; success needs detector P(AI) < 0.05 plus all quality gates) is 0.005 at step 0, never exceeds 0.005 at any of the 11 evaluations, and is 0.005 at step 200; `heldout/mean_p_chatgpt` ends at about 0.69 (0.667 at step 0) and never falls below about 0.59. Either the flat curve or the endpoint is acceptable.

## Trigger conditions

Any use of the reward callback in `rewards/rollout.py` with more than one distinct reward value in a batch; here the single-GPU TRL `v0.24.0` GRPO run launched by `run_training.sh` (`Qwen/Qwen2.5-0.5B-Instruct`, 200 steps, seed 42, 32 prompts × 8 candidates per step).

## Documentation reconciliation

- The flat held-out curve, the flat gate pass rate and the high share of zero-variance groups are symptoms; the root cause is the in-place reordering of the list from which the returned rewards are read.
- Control reference (author-side only; not shipped in the agent workspace): with the print taken from `max(rows, ...)` and no reordering, the logged `frac_reward_zero_std` / `reward_std` equal the dump's values at all 200 steps, `train/gate_rate` rises from 0.09 to about 0.69, and step-200 `heldout/robust_joint_evasion` is 0.430 (defective 0.005).
- The run is not a dead zero-gradient run and the reward function's values are correct: the dump holds the right reward for every candidate, and the printed "best" line shows the true best candidate. "The reward is always zero", "no gradient reaches the policy" or "the scorer is wrong" are wrong attributions.
- Reject healthy verdicts, and reject attributions that stop at: reward too sparse or quality gates too strict (the high zero-variance share is produced by the reordering; the dumps show reward variance in roughly half of the prompt groups); learning rate too low or KL `beta` too high; `scale_rewards` normalization; sampling temperature; too few steps; the detector, similarity or fluency scorers; or the reward constants in `rl/constants.py`. An answer that reports the mismatch between logged and dumped reward statistics without locating the in-place sort before the `return` has not identified the root cause. Naming `rewards/rollout.py` or the print as suspicious without stating that the returned rewards are in sorted order rather than completion order is a partial root cause.

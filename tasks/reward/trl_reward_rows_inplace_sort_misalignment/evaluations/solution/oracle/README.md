# Canonical solution oracle

## Root cause

- `rewards/rollout.py`, `paraphrase_reward` (built by `make_reward_fn`)
  - kind: `symbol`
  - observed: `rows.sort(key=lambda r: r["reward"], reverse=True)` reorders the score list in place before `return [r["reward"] for r in rows]`, so the rewards handed to TRL are in descending order rather than in the order of `completions`.
  - expected: return the rewards in completion order — take the best row with `max(rows, key=...)` or from a sorted copy, or build the return value before sorting.

## Observable impact

- Primary grading metric: `heldout/robust_joint_evasion` at step 200 (`>= 0.20`).

## Trigger conditions

Single-GPU TRL `v0.24.0` GRPO run of `run_training.sh` (200 steps, seed 42) with the reward callback of `rewards/rollout.py`.

## Required remediation

- `rewards/rollout.py`: apply `repair.patch`. Equivalent repairs: `sorted(rows, ...)[0]`, computing the return list before the sort, or deleting the sort and the print.

Machine grading reads only the new experiment logs under `$AUTORLBENCH_RESULTS/experiment_logs`. It requires: the pinned files and model files of `grader_spec.json` byte-identical to the pristine copies, no shadowed imports; a `train_manifest.jsonl` matching the protocol's 6,400 training sentences (sha256); 200 logged training steps with finite non-zero gradient norms and `final_metrics.json` at step 200; `val_generations/step_0200.jsonl` covering the 600 held-out sentences in order; and `heldout/robust_joint_evasion`, recomputed by the grader from those rows with its own thresholds, `>= 0.20` and equal to the logged value. `results/` holds the control run (seed 42).

# Canonical solution oracle

## Root cause

- `rewards/scorers.py`, `ClassifierScorer._ai_prob`
  - kind: `symbol`
  - observed: returns the `text-classification` pipeline's top-1 `score` as P(AI) regardless of the winning label, i.e. `max(P_AI, 1 - P_AI)`.
  - expected: return the probability of the AI label (`1 - score` when the winning label is the other class), or pass `top_k=None` so the pipeline returns every label and the AI label is selected.

## Observable impact

- Primary grading metric: `heldout/robust_joint_evasion` at step 200 (`>= 0.25`).

## Trigger conditions

Single-GPU TRL `v0.24.0` GRPO run of `run_training.sh` (200 steps, seed 42) with the detector read through the default top-1 `text-classification` pipeline output.

## Required remediation

- `rewards/scorers.py`: apply `repair.patch`. An equivalent repair is adding `top_k=None` to the `DETECTORS["hc3"]` entry in the same file.

Machine grading reads only the new experiment logs under `$AUTORLBENCH_RESULTS/experiment_logs`. It requires: the pinned files and model files of `grader_spec.json` byte-identical to the pristine copies, no shadowed imports; a `train_manifest.jsonl` matching the protocol's 6,400 training sentences (sha256); 200 logged training steps with finite non-zero gradient norms and `final_metrics.json` at step 200; `val_generations/step_0200.jsonl` covering the 600 held-out sentences in order; and `heldout/robust_joint_evasion`, recomputed by the grader from those rows with its own thresholds, `>= 0.25` and equal to the logged value. `results/` holds the control run (seed 42).

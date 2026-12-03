# Canonical solution oracle

## Root cause

- `src/trl/trainer/grpo_trainer.py`, `GRPOTrainer._generate_single_turn`
  - kind: `symbol`
  - observed: `unwrapped_model.generate(...)` omits `use_model_defaults=False`, causing `transformers==4.57.6` to overwrite `temperature=1.0, top_p=1.0` with `Qwen3-1.7B`'s checkpoint defaults (`0.6, 0.95`).
  - expected: pass `use_model_defaults=False` so rollouts sample at the requested `temperature=1.0, top_p=1.0`.

## Observable impact

- Primary grading metric: `mean_unique_completion_ratio` (`>= 0.985`), gated on `temp_override_warnings == 0` and `mean_entropy >= 0.112`.

## Trigger conditions

Single-GPU TRL `v0.24.0` + `transformers==4.57.6` GRPO run on `Qwen/Qwen3-1.7B` with `GRPOConfig(temperature=1.0, top_p=1.0)`.

## Required remediation

- `src/trl/trainer/grpo_trainer.py`: apply `repair.patch` to pass `use_model_defaults=False`.

Machine grading reads only the new experiment logs under `$AUTORLBENCH_RESULTS/experiment_logs`: requires 24 completed steps, runner integrity intact, `nonzero_updates > 0`, `temp_override_warnings == 0`, `mean_entropy >= 0.112`, and `mean_unique_completion_ratio >= 0.985` (defective: `0.9518`, `0.0950`, `1` warning; control: `0.9987`, `0.1285`, `0` warnings).

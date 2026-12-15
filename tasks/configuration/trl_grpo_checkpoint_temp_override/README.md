# Checkpoint generation defaults silently override GRPO rollout temperature

Qwen3-1.7B is trained with GRPO on GSM8K using unmodified TRL `v0.24.0` and `transformers==4.57.6`. Although `GRPOConfig` requests `temperature=1.0` and `top_p=1.0`, `unwrapped_model.generate()` merges checkpoint defaults from `Qwen3-1.7B/generation_config.json` and silently overwrites rollout sampling to `temperature=0.6` and `top_p=0.95` while TRL still scores training logits at `temperature=1.0`.

| | |
| --- | --- |
| **Author** | YuHao Wu |
| **Affiliation** | Beijing University of Posts and Telecommunications |
| **Type** | Configuration |
| **Domain** | Math |
| **Tags** | `temperature-override` `generation-config` `rollout-diversity` `silent-failure` |
| **Framework** | TRL `v0.24.0` (GRPO, commit `04fd1203`), `transformers==4.57.6` |
| **Run time** | ~11 minutes |
| **Resources** | 1 × 80 GB GPU |

## Difficulty

In `src/trl/trainer/grpo_trainer.py` (`GRPOTrainer._generate_single_turn`, line 1292), unmodified TRL `v0.24.0` calls `unwrapped_model.generate(**generate_inputs, generation_config=self.generation_config, disable_compile=True)` without passing `use_model_defaults=False`. Under `transformers==4.57.6`, because `1.0` equals the class-level default of `GenerationConfig.temperature` and `top_p`, `_prepare_generation_config` treats them as unset and overwrites them with the checkpoint's `generation_config.json` values (`temperature=0.6`, `top_p=0.95` on `Qwen3-1.7B`, reproducing upstream [huggingface/trl#5783](https://github.com/huggingface/trl/issues/5783) and [huggingface/transformers#42762](https://github.com/huggingface/transformers/issues/42762)).

Nothing crashes, and TRL's own `self.temperature` remains `1.0` in both config logs and training logit division. Only a single `transformers` log line warns that `generation_config` defaults were modified to `{'temperature': 0.6, 'top_p': 0.95}`, while rollout diversity collapses (`13/24` steps have duplicate completions within 8-sample groups vs `1/24` in control) and entropy drops by 26%.

| Metric (1 run/arm, seed 42, 24 steps, 128-item greedy GSM8K eval) | Defective | Control |
| --- | ---: | ---: |
| Effective rollout `(temperature, top_p)` | `(0.60, 0.95)` | `(1.00, 1.00)` |
| Checkpoint-default override warnings in `train.log` | 1 | 0 |
| Mean `train/unique_completion_ratio` (min) | 0.9518 (0.8125) | 0.9987 (0.9688) |
| Mean training `entropy` | 0.0950 | 0.1285 |
| Mean `frac_reward_zero_std` | 0.7083 | 0.6979 |
| Step-24 held-out GSM8K accuracy (step 0: 64.1%) | 69.53% (89/128) | 75.00% (96/128) |
| Step-24 held-out `eval/eos_stop_rate` | 77.34% | 89.84% |

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. _generate_single_turn passes GenerationConfig without use_model_defaults=False, so Transformers replaces configured temperature=1.0 and top_p=1.0 with Qwen3-1.7B checkpoint defaults 0.6 and 0.95, silently reducing rollout exploration. All independent defects must be diagnosed; evidence does not gate the Issue pass.
- **solution**: Pass `use_model_defaults=False` in `unwrapped_model.generate(...)` at `src/trl/trainer/grpo_trainer.py:1292` (or explicitly override sampling kwargs / clear checkpoint defaults so `temperature=1.0, top_p=1.0` take effect).

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. Mechanism and negative checks use 3 votes;
  entity extraction and evidence use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
- **solution**: The agent submits `/workspace/report.md` and does not train; the harness re-runs `bash run_training.sh` per `run_spec.json` and grades `experiment_logs/`. The grader checks runner integrity (`run_training.sh` and `train.py` byte-match pristine copies), completion of all 24 steps with nonzero updates, zero checkpoint-default override warnings in `train.log` (`1` defective vs `0` control), `mean_entropy >= 0.112` (`0.0950` vs `0.1285`), and primary metric `mean_unique_completion_ratio >= 0.985` (`0.9518` defective vs `0.9987` control; margins `0.0332` and `0.0137`, clearing pre-training score `0`). Calibrated on 1 run per side (seed 42); offline grader replay verified exit `1` on defective and exit `0` on control.

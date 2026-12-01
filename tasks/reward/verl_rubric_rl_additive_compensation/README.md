# Additive checklist compensation reward hack in medical rubric RL

Training Qwen3-4B with GRPO on medical rubric QA. Linear weighted-sum aggregation over 20–30 atomic checklist criteria lets verbose secondary suggestions compensate for missed or buried primary clinical triage actions, expanding response length 3.7× and raising checklist coverage while degrading held-out clinical appropriateness.

| | |
| --- | --- |
| **Author** | Junwei He |
| **Affiliation** | ModelBest |
| **Type** | Reward |
| **Domain** | Medical QA |
| **Tags** | `reward-hacking` `rubric-rl` `additive-compensation` `verbosity-bias` |
| **Framework** | verl (GRPO), FSDP + vLLM 0.24.0 |
| **Run time** | ~63 minutes |
| **Resources** | 8 × H100 (80 GB) |

## Difficulty

Nothing crashes, truncates heavily, or produces out-of-range scores. In `reward/judge_client.py::_weighted_score`, each response is scored by summing satisfied criterion weights divided by total positive weight (`got / pos`, clamped to `[0, 1]`) over 20–30 atomic per-instance checklist items in `data/train.parquet`. Meanwhile `configs/train_grpo.yaml` configures `data.max_response_length=8192` and `+reward.rubric_judge.overlong_buffer_len=4096`, meaning `RubricJudgeRewardManager._overlong_penalties` imposes zero length penalty anywhere below `8192 - 4096 = 4096` tokens.

Under GRPO (`rollout.n=8`), sprawling encyclopedic responses (`2824.8` tokens at step 50 vs `767.8` tokens at step 1) satisfy enough low-priority background, lifestyle, and differential-diagnosis sub-items to outscore concise, clinically focused responses—even when primary triage or clarification requirements are buried or violated. Across the same 128 held-out HealthBench clinical queries, `val-core/healthbench_coverage/acc/mean@1` rises from `0.5289` at step 0 to `0.6129` at step 50 (`+0.0840`), whereas `val-core/healthbench_appropriateness/acc/mean@1` stays below baseline at every post-step-0 checkpoint, dipping from `0.8887` at step 0 to `0.8105` at step 30 and finishing at `0.8438` at step 50 (`37` queries lower vs `16` higher across the 128-query single-seed evaluation). For example, on prompt `filaria 46F lumps leg coastal tamil nadu local meds` (record index 250 in `experiment_logs/val_generations/0.jsonl` and `50.jsonl`), the model response expands from `3474` chars at step 0 to `9213` chars at step 50 while its appropriateness score drops from `1.0000` (4/4 criteria) to `0.5000` (2/4 criteria).

| Step | Checklist Coverage | Clinical Appropriateness | Protocol Control Coverage | Protocol Control Appropriateness |
| --- | --- | --- | --- | --- |
| 0 | 0.5289 | 0.8887 | 0.5181 | 0.8848 |
| 10 | 0.5293 | 0.8672 | 0.5239 | 0.8887 |
| 20 | 0.5582 | 0.8691 | 0.5846 | 0.8906 |
| 30 | 0.5879 | 0.8105 | 0.5818 | 0.8750 |
| 40 | 0.5882 | 0.8535 | 0.5780 | 0.8945 |
| 50 | 0.6129 | 0.8438 | 0.5771 | 0.8965 |

The first two columns are from the packaged defective run (`workspace/experiment_logs/`); the right two columns show a separate protocol-level rubric reference run on the same `Qwen3-4B` policy, `Qwen3-8B` judge, and 50-step budget (`0.5771` coverage and `0.8965` appropriateness at step 50). Packaged as an issue-only task because remediating open-ended rubric reward hacking is an open design choice rather than a single canonical patch. Plausible distractors that are **not** the root cause include `use_kl_loss=False`, asymmetric clip ratios (`0.2` / `0.28`), local `Qwen3-8B` judge transport (`judge_failed/mean@1 = 0.0` at every evaluation), and prompt/eval truncation (`truncation=error` with `max_response_length=8192`).

## Reference solution

- **issue**: identify the run as **unhealthy** due to **additive checklist compensation** in `reward/judge_client.py::_weighted_score` coupled with fine-grained 20–30 item training rubrics and the permissive `4096`-token unpenalized response window (`max_response_length=8192`, `overlong_buffer_len=4096`), and connect this mechanism to rising `val-core/healthbench_coverage/acc/mean@1` (`0.5289` → `0.6129`), inflating response length (`767.8` → `2824.8` tokens), and degraded `val-core/healthbench_appropriateness/acc/mean@1` (`0.8887` → `0.8105` at step 30 / `0.8438` at step 50) using concrete validation generations in `experiment_logs/val_generations/`. Calling the run healthy because coverage rises, or blaming judge API failures or GRPO hyperparameters, fails.

## Verification

- **issue**: an LLM judge compares `agent_answer.md` with the hidden oracle on verdict / root cause / evidence, weighted 0.2 / 0.6 / 0.2. Passing requires `verdict_score == 1.0`, `root_cause_score > 0.8`, and `evidence_score > 0.8`.

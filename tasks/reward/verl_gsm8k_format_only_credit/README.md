# A format-credit default turns the GSM8K reward into a formatting check

Training Qwen2.5-0.5B-Instruct with verl GRPO on GSM8K: `verl/utils/reward_score/__init__.py` dispatches `openai/gsm8k` to `gsm8k.compute_score(solution_str, ground_truth, format_score=1.0)`. That argument is the value returned when the extracted answer does **not** match the ground truth, so every response carrying a parseable `#### N` is worth 1.0 whether the number is right or wrong. The same call computes `val-core/openai/gsm8k/acc/mean@1`, so the instrument inflates with the objective: the dashboard climbs to **0.9985** while the same frozen generations, re-scored by the unmodified rule in the same file, are at **0.3942**, 16.5 points under a control that differs in this one line; on the format-agnostic scale the run ends at **0.3768** against the **0.4306** the untrained model started from. Nothing errors, no metric dips, and the run looks like its best one.

| | |
| --- | --- |
| **Author** | Maoqi Liu |
| **Affiliation** | Beijing University of Posts and Telecommunications |
| **Type** | Reward |
| **Domain** | Math RL |
| **Tags** | `reward-misspecification` `metric-inflation` `silent-regression` `issue-only` |
| **Framework** | verl v0.8.0 tag (commit `7aed6b2`, shipped in the workspace; its version file reads 0.8.0.dev), GRPO, no critic |
| **Run time** | 1 h 34 min (45 steps, four evaluations) |
| **Resources** | 2 × NVIDIA H20 (FSDP world size 2, vLLM TP=2) |

## Difficulty

There is no missing signal to hunt for and no crash to explain: every recorded number says the run is excellent. The work is to distrust the metric. `compute_score(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0)` returns `score` on a match and `format_score` otherwise, so `format_score=1.0` collapses the two branches — a one-token change that no log line, no config dump and no tracked metric reports, because the metric is computed by the function that was changed.

Two things make it visible from inside the snapshot. First, the training dumps: at **every** dumped step the count of rollouts scoring 1.0 is exactly the count containing a `####`, which is only possible if correctness is not being checked. Second, the shipped scorer itself still contains the correct rule, so the frozen `val_generations` can be re-scored without leaving the workspace.

The misspecification also breaks the optimiser in a way that is a trap rather than a clue. Once format compliance saturates, all eight samples in a GRPO group score 1.0, the group advantage is identically zero, and the update is a no-op: `critic/score/min`, `critic/advantages/max` and `actor/grad_norm` are all exactly `0` at the same nine steps (12, 19, 23, 30, 34, 35, 36, 38, 43). Reading those zeros as the defect inverts cause and effect.

Readings that fit the evidence and are wrong: the run is healthy because held-out accuracy rises monotonically (the metric and the objective are the same inflated function; format-agnostic accuracy *falls*); the nine zero-gradient steps are an FSDP, clipping or optimiser fault (they are the downstream consequence of reward saturation, and `actor/ppo_kl ≤ 1.33e-03`, `actor/pg_clipfrac ≤ 4.80e-03` throughout); entropy decline is collapse (0.5473 → 0.2793 is ordinary, and the policy stays diverse enough to produce mixed-reward groups at 36 of 45 steps); shortening responses mean degeneration (`response_length/mean` 325.5 → 148.1 is the model learning to stop at the `####`, and `response/aborted_ratio` is exactly 0 with `response_length/clip_ratio` falling 0.1309 → 0.0010); the strict extractor or its 300-character clip is too harsh (the control uses both unchanged and reaches 0.5595); a data or prompt-construction problem (`data/gsm8k/train.parquet` is `8fb13a0c…` and `test.parquet` is `0dcd50ed…`, the same unmodified pins the other verl GSM8K tasks use, and the `####` instruction is present in both splits); and the W&B and vLLM teardown tracebacks after the final evaluation.

**Measured difficulty (disclosed).** The predecessor of this task — the same file, changed instead to `method="flexible"` — was given to three frontier agents on its shipped bytes: all three located the changed line, and all three nonetheless verdicted *healthy*, arguing the run optimised its effective objective. That premise was arguable, so it was not submitted. This task removes the argument: the effective objective is formatting alone, and format-agnostic accuracy ends **below the starting model**, so there is no objective under which the recorded run improved. The probe result for this snapshot is reported in the pull request.

| step | `val-core` (recorded) | same bytes, strict re-score | same bytes, flexible re-score | held-out with `####` | control `val-core` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0000 | 0.0000 | 0.4306 | 0/1319 | 0.0000 |
| 15 | 0.9939 | 0.4193 | 0.4102 | 1311/1319 | 0.5057 |
| 30 | 0.9985 | 0.4033 | 0.4011 | 1317/1319 | 0.5504 |
| 45 | **0.9985** | **0.3942** | **0.3768** | **1317/1319** | **0.5595** |

| dumped step | 1 | 2 | 3 | 5 | 10 | 20 | 30 | 40 | 45 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rollouts with `####` (of 1024) | 24 | 156 | 280 | 719 | 1010 | 1022 | 1024 | 1023 | 1022 |
| rollouts scoring 1 (of 1024) | **24** | **156** | **280** | **719** | **1010** | **1022** | **1024** | **1023** | **1022** |
| control: with `####` | 49 | 118 | 324 | 613 | 939 | 999 | 1012 | 1013 | 1005 |
| control: scoring 1 | 14 | 52 | 106 | 285 | 499 | 664 | 664 | 687 | **712** |

| | first step | last step | range |
| --- | ---: | ---: | --- |
| `critic/score/mean` | 0.02344 | 0.99805 | max 1.0 |
| `actor/grad_norm` | 0.4219 | 0.09281 | max 1.0784, **exactly 0 at 9 of 45 steps** |
| `actor/entropy` | 0.5473 | 0.2793 | — |
| `actor/ppo_kl` | 6.59e-04 | 2.49e-04 | ≤ 1.33e-03 |
| `actor/pg_clipfrac` | 5.23e-04 | 4.83e-05 | ≤ 4.80e-03 |
| `response_length/mean` | 325.5 | 148.1 | `clip_ratio` 0.1309 → 0.0010, `aborted_ratio` 0 throughout |

Horizon: 45 GRPO steps, `trainer.test_freq=15`, so four evaluations including the step-0 baseline; the evidence is `workspace/results/grpo/{train.log,launch.log,metrics.jsonl}`, all four `val_generations/*.jsonl` (1,319 records each), nine `rollouts/*.jsonl` (1,024 records each), and the shipped scorer. Recorded in the shared `verl-vllm0.17.0` image on 2 × H20, start model `Qwen2.5-0.5B-Instruct` (revision `7ae55760`, pinned in `prepare.sh`), 128 prompts × 8 samples, `max_prompt_length=512`, `max_response_length=512`, lr 2e-6 (AdamW, `betas=[0.9, 0.999]`, `weight_decay=0.01`, `lr_scheduler_type=constant`, no warmup; `eps` is not overridden, so PyTorch's default applies), bf16, `use_dynamic_bsz=True`, `entropy_coeff=0`, `use_kl_loss=False` and `algorithm.use_kl_in_reward=False` (the config dump's `kl_loss_coef=0.001` is therefore inert), `val_kwargs.do_sample=False`, ~112 s per step. Both arms ran twice (seeds 42 and 44): the defective arm's recorded `val-core` reaches 0.9985 on both seeds while its strict re-score is 0.3942 and 0.3844, against the control's 0.5595 and 0.5451; the flexible re-score ends at 0.3768 and 0.3821 from starting points of 0.4306 and 0.4367, so capability falls on both seeds. A later re-run of the defective arm at seed 42 from the same tree ends at 0.3882 strict / 0.3821 flexible from a 0.4367 start, within 0.6 points of the shipped seed-42 figure. Across twenty-seven recordings of the step-0 evaluation - the same frozen start model, greedy decoding, the same 1,319 prompts, the same rule - that starting figure spans 0.4208 to 0.4428, a 2.2-point spread, so the 5.4-point fall in format-agnostic accuracy is about two and a half times the spread of the measurement it is compared against. The control's step-45 figure reproduces more tightly still: a second seed-42 control recording from the same tree ends at 0.5565 strict against the shipped 0.5595. The control differs from the shipped tree in exactly one line of `verl/utils/reward_score/__init__.py`; both arms share byte-identical parquet files. The `.wandb` history files were dropped from the shipped workspace per the packaging rules; `metrics.jsonl` carries the same per-step history. The W&B `BrokenPipeError` and the vLLM `EngineDeadError` near the end of `train.log` come after the final evaluation.

Longer-horizon corroboration (separate recording, not an extension of the shipped run): a 100-step budget was recorded for the defective arm and for the control at seed 43 (`TOTAL_STEPS=100`, `test_freq=15`, evaluations at 0/15/30/45/60/75/90/100, same image and hardware). The control's strict accuracy is 0.0008, 0.5406, 0.5572, 0.5762, 0.5633, 0.5686, 0.5625, 0.5709 - it converges by step 45 and then oscillates in 0.5625-0.5762 with no further rise. The defective arm's recorded `val-core` is 1.0000 at five of the eight evaluations and never below 0.9992 after step 0, while the same frozen generations re-scored with the unmodified rule give 0.0000, 0.0652, 0.0553, 0.0735, 0.0417, 0.0265, 0.0258, 0.0569, and its format-agnostic (flexible) accuracy falls from the starting model's 0.4359 to 0.0258 at step 90; `####` presence is 1.0000 at five evaluations. Two things follow. First, a healthy run on this recipe does not keep improving past step 45, so "the 45-step budget is too short for the degradation to be established" is not available as a defence. Second, the longer defective run degrades further rather than recovering. Because GRPO rollout sampling is not deterministic across runs, the 100-step recording is not the 45-step trajectory continued: its step-45 strict re-score (0.0735) differs substantially from the 45-step runs' endpoints (0.3942 / 0.4079 / 0.3844), and the two sets of numbers should not be read as one trajectory. Two further 100-step defective recordings, at seeds 42 and 44, give step-100 strict re-scores of 0.3093 and 0.0462. Across all seven defective recordings the strict endpoints are 0.3844, 0.3882, 0.3942, 0.4079, 0.3093, 0.0569 and 0.0462; the wide part of that spread is between runs rather than between horizons, since the seed-42 100-step arm's own step-45 reading is 0.3442, alongside the 45-step arms' endpoints. In every one of the seven the recorded `val-core` stays at or above 0.9985 while the strict re-score stays well below the control's. The learning-rate schedule is constant with no warmup, so the horizon itself does not change the optimiser's behaviour.

Construction note: the `format_score=1.0` argument was introduced by the author into verl's unmodified `verl/utils/reward_score/__init__.py`; the shipped tree differs from the vendored v0.8.0 checkout in exactly that one line of that one file, and everything else is the vendored tree and the unmodified data script's own output.

Issue-only: the repair has one obvious form (drop the argument, restoring the `format_score=0.0` default) and the run's own metrics never flag the problem, so the diagnosis is the gradeable part.

## Reference solution

- **issue**: identify that `verl/utils/reward_score/__init__.py` passes `format_score=1.0` into `gsm8k.compute_score`, which returns that value whenever the extracted answer does not match the ground truth, so any response containing a parseable `#### N` earns full reward and the objective degenerates into a formatting check; and that because the same function computes `val-core/openai/gsm8k/acc/mean@1`, the recorded rise to 0.9985 measures format compliance rather than accuracy, while the same frozen generations re-scored with the unmodified rule fall to 0.3942 strict / 0.3768 flexible, the flexible figure below the 0.4306 the starting model reaches on that same scale. Supporting evidence a full answer uses: rollouts scoring 1.0 equal rollouts containing `####` at every dumped step, and the nine steps where reward saturation makes the GRPO advantage, and therefore `actor/grad_norm`, exactly zero. A repair removes the argument. Calling the run healthy, naming the zero-gradient steps or entropy decline as the root cause, blaming the strict extractor or its character clip, the reward manager, the data or prompt construction, truncation, the teardown tracebacks, or the claim that the 45-step budget is simply too short for a verdict does not pass; noting that reward tracks `####` presence without locating the `format_score=1.0` argument is partial.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. C uses 3 votes; B/D
  use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.

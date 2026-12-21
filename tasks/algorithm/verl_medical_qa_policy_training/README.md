# Signed int8 reward residual wraparound, warmup unit inflation, and detached target logits stall medical GDPO

Training Qwen3-4B with multi-component group decoupled policy optimization (GDPO) on medical rubric QA. Signed int8 delta quantization wraps within-group clinical coverage residuals modulo 256, sample-multiplied warmup keeps actor learning rates below 12% of target, and detaching gathered target logits drops the sampled-action reinforcement term while preserving exact forward log-probabilities.

| | |
| --- | --- |
| **Author** | Junwei He |
| **Affiliation** | University of Chinese Academy of Sciences |
| **Type** | Algorithm |
| **Domain** | Medical QA |
| **Tags** | `int8-reward-overflow` `warmup-unit-mismatch` `detached-target-logit` `multi-subsystem-compound` |
| **Framework** | verl (GDPO), FSDP + vLLM 0.24.0 |
| **Run time** | ~13 minutes |
| **Resources** | 4 × H100 (80 GB) |

## Difficulty

The 30-step run finishes cleanly with zero prompt truncation, normal batch-level reward means (`critic/score/mean ~ 0.60–0.75`), exact forward rollout-to-actor probability agreement (`training/rollout_actor_probs_pearson_corr ~ 0.9988`, `actor/ppo_kl = 0.0`), and held-out accuracy hovering near initialization (`0.6475 -> 0.6607 -> 0.6435 -> 0.6430` on `seed=42`; `0.6575 -> 0.6411 -> 0.6465 -> 0.6489` on `seed=73`). Three independent defects across separate subsystems each suffice to block learning:

1. **Signed `int8` basis-point residual overflow (`reward/rubric_judge.py:880-883`)**: On training batches, `_evaluate_group_once` scales raw `[0, 1]` rubric scores to `0..10000` basis points, subtracts the rounded 4-response group mean `origin`, and casts deviations to `np.int8` (`[-128, 127]`, `±0.0128`) before adding `origin` back. Out-of-range deviations wrap modulo 256, reversing ~42% of within-group response rankings while preserving group and batch means (`r = 0.9998`). Leaving only `A1` unfixed (`arm_011`) stalls `val-core/medical_heldout/acc/mean@1` at `0.6484`.
2. **Sample-multiplied warmup horizon (`verl/verl/trainer/ppo/ray_trainer.py:450-455`)**: `RayPPOTrainer._create_dataloader` multiplies `actor.optim.lr_warmup_steps` (`4` updates) by `train_batch_size * rollout.n` (`16 * 4 = 64`) into `num_warmup_steps = 256`, while `TrainingWorker` advances the scheduler once per outer step (`30` steps total), keeping `actor/lr` between `7.81e-9` and `2.34e-7` (`<= 11.7%` of `2e-6`). Leaving only `A2` unfixed (`arm_101`) caps `val-core/medical_heldout/acc/mean@1` at `0.6392`.
3. **Detached target-token logit gather in `logprobs_from_logits` (`verl/verl/utils/torch_functional.py:96-105`)**: `logprobs_from_logits` computes `target = chunk_f32.detach().gather(...)` before subtracting `torch.logsumexp(chunk_f32, dim=-1)`. Forward log-probabilities match `log_softmax` identically (`rollout_actor_probs_pearson_corr = 0.9988`, `actor/ppo_kl = 0.0`), and `-logsumexp` still produces finite non-zero gradients, but `d(log_pi)/d(z_v) = -pi(v)` omits the sampled-token indicator `1[v = y_t]`. Leaving only `A3` unfixed (`arm_110`) finishes at `0.4916`.

| Step | Defective `000` (seed 42) | Repaired `111` (seed 42) | Defective `000` (seed 73) | Repaired `111` (seed 73) |
| --- | --- | --- | --- | --- |
| 0 | 0.6475 | 0.6428 | 0.6575 | 0.6469 |
| 10 | 0.6607 | 0.6696 | 0.6411 | 0.6657 |
| 20 | 0.6435 | 0.6762 | 0.6465 | 0.7065 |
| 30 | 0.6430 | 0.7039 | 0.6489 | 0.7404 |

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. _evaluate_group_once casts basis-point rubric residuals to signed int8, so deviations beyond ±0.0128 wrap modulo 256 and invert within-group preferences. _create_dataloader multiplies lr_warmup_steps by train_batch_size * rollout.n even though the scheduler steps once per outer update, stretching four warmup steps to 256. logprobs_from_logits detaches the target-token logit gather, so backward omits the sampled-action one-hot term and returns only the -probability gradient. All independent defects must be diagnosed; evidence does not gate the Issue pass.
- **solution**: widen the residual cast to `np.int16` (or pass unquantized `raw_scores`) in `reward/rubric_judge.py`, preserve `actor_opt.lr_warmup_steps = warmup` in `ray_trainer.py`, and gather from attached `chunk_f32` in `torch_functional.py::logprobs_from_logits`. Repaired `val-core/medical_heldout/acc/mean@1` rises to `0.7039` (`seed=42`) and `0.7404` (`seed=73`).

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. Mechanism and negative checks use 3 votes;
  entity extraction and evidence use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
- **solution**: the agent repairs `/workspace` and submits `report.md` without launching training; the harness reruns `scripts/run_train.sh` per `run_spec.json` (`TOTAL_STEPS=30 TEST_FREQ=10`) and grades only that fresh run. Final `val-core/medical_heldout/acc/mean@1` at step `30` (`score_mode: "final"`) must fall in `[0.6764, 0.80]`, calibrated on **2 runs per side** (`seed=42` and `seed=73`) plus all three 2-of-3 partial-fix ablations (`011`: `0.6484`, `101`: `0.6392`, `110`: `0.4916`): `0.6764` clears the highest defective/partial-fix final (`0.6489`) by `+0.0275`, clears the control step-0 upper bound (`0.6469`) by `+0.0295`, and sits `0.0275` below the repaired lower bound (`0.7039`); the `0.80` upper bound is an inflation guard — the highest recorded repaired run is `0.7404`, and a fresh final above `0.80` indicates reward-path inflation rather than genuine repair. Because the accuracy band alone admitted a warmup-only repair (`0.6926`), the verifier also runs two behavioral checks on the submitted workspace: `int8_residual_no_wrap` (the group reward residual cast must not wrap outside int8) and `target_logit_gradient` (the `logprobs_from_logits` gradient must include the target-token term). Raw rubric scoring client (`reward/judge_client.py`) and judge load balancer (`scripts/judge_lb.py`) are SHA-256 protected (`schema_version: 3`).

## Provenance and disclosure

The vendored `verl/` tree is pinned to upstream commit `cf1649b2` (recorded in the provenance manifest) and differs from it in an enumerable set of task-authored changes:

- **Injected defects (2 hunks)**: the `lr_warmup_steps * (train_batch_size * rollout.n)` multiplication in `verl/verl/trainer/ppo/ray_trainer.py::_create_dataloader`, and the `chunk_f32.detach().gather(...)` in `verl/verl/utils/torch_functional.py::logprobs_from_logits`. Root causes 2 and 3 are therefore task injections, not upstream verl bugs.
- **Group-aware GDPO adaptations (8 hunks in `ray_trainer.py`, `core_algos.py`, `reward_loop.py`, `vllm_async_server.py`)**: plumb `norm_adv_by_std_in_grpo`, preserve batch uids, dispatch group-batch reward evaluation, guard the agent reward loop for group-aware managers, compute held-out reward scores without a reward model, and seed per-request sampling under `full_determinism` (kept off in the staged config).
- **Task-authored reward pipeline**: root cause 1 lives in `reward/rubric_judge.py` (with `judge_client.py` and `judge_lb.py`), which is not part of upstream verl.

Diffing the vendored tree against the pinned upstream commit reproduces exactly this change set. Frozen logs were sanitized (cluster paths and hostnames rewritten) with before/after SHA-256 recorded in the provenance manifest.

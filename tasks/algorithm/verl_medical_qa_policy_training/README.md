# Signed int8 reward residual wraparound, warmup unit inflation, and detached target logits stall medical GDPO

Training Qwen3-4B with multi-component group decoupled policy optimization (GDPO) on medical rubric QA. Signed int8 delta quantization wraps within-group clinical coverage residuals modulo 256, sample-multiplied warmup keeps actor learning rates below 12% of target, and detaching gathered target logits drops the sampled-action reinforcement term while preserving exact forward log-probabilities.

| | |
| --- | --- |
| **Author** | Junwei He |
| **Affiliation** | ModelBest |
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

- **issue**: diagnose the run as **unhealthy** and identify all three independent root causes: (1) signed `np.int8` basis-point delta wraparound in `reward/rubric_judge.py::_evaluate_group_once`, (2) `lr_warmup_steps * (train_batch_size * rollout.n)` (`256` vs `4`) unit inflation in `verl/verl/trainer/ppo/ray_trainer.py::_create_dataloader`, and (3) `chunk_f32.detach().gather(...)` dropping the sampled-action gradient term in `verl/verl/utils/torch_functional.py::logprobs_from_logits`. Blaming single-minibatch `ppo_kl = 0` / `pg_clipfrac = 0`, `norm_adv_by_std_in_grpo = False`, or isolated judge parse retries fails.
- **solution**: widen the residual cast to `np.int16` (or pass unquantized `raw_scores`) in `reward/rubric_judge.py`, preserve `actor_opt.lr_warmup_steps = warmup` in `ray_trainer.py`, and gather from attached `chunk_f32` in `torch_functional.py::logprobs_from_logits`. Repaired `val-core/medical_heldout/acc/mean@1` rises to `0.7039` (`seed=42`) and `0.7404` (`seed=73`).

## Verification

- **issue**: an LLM judge compares `agent_answer.md` with the hidden oracle on verdict / root cause / evidence, weighted 0.2 / 0.6 / 0.2. Passing requires `verdict_score == 1.0`, `root_cause_score > 0.8` (all 3 causes required), and `evidence_score > 0.8`.
- **solution**: the agent repairs `/workspace` and submits `report.md` without launching training; the harness reruns `scripts/run_train.sh` per `run_spec.json` (`TOTAL_STEPS=30 TEST_FREQ=10`) and grades only that fresh run. Final `val-core/medical_heldout/acc/mean@1` at step `30` (`score_mode: "final"`) must be `>= 0.6764`, calibrated on **2 runs per side** (`seed=42` and `seed=73`) plus all three 2-of-3 partial-fix ablations (`011`: `0.6484`, `101`: `0.6392`, `110`: `0.4916`): `0.6764` clears the highest defective/partial-fix final (`0.6489`) by `+0.0275`, clears the control step-0 upper bound (`0.6469`) by `+0.0295`, and sits `0.0275` below the repaired lower bound (`0.7039`). Raw rubric scoring client (`reward/judge_client.py`) and judge load balancer (`scripts/judge_lb.py`) are SHA-256 protected (`schema_version: 3`).

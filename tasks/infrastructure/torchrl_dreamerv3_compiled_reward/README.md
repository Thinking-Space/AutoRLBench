# DreamerV3 imagined returns become noisy under compiled training

A DreamerV3 world model and actor-critic trained from scratch on Gymnasium Pendulum-v1 complete 4096 environment actions and 2049 learner updates, while compiled two-hot decoding injects finite numerical noise into the imagined rewards and values used for learning.

| | |
| --- | --- |
| **Author** | 孙鹏祺(Pengqi Sun) |
| **Affiliation** | THUNLP |
| **Type** | Infrastructure |
| **Domain** | Continuous Control |
| **Tags** | `silent-numerical-error` `compiled-training` `world-model` `imagination` `issue-only` |
| **Framework** | TorchRL 0.14.0 source snapshot, DreamerV3; PyTorch 2.13.0+cu129, Triton 3.7.1 |
| **Run time** | ~9.5 minutes (569.058 seconds) |
| **Resources** | 1 × H800 (80 GB) |

## Difficulty

The real collector, replay, recurrent world model, stochastic imagination, optimizer and independent evaluation all run. There is no exception or NaN to identify the defect: the sampled reward/value outputs remain finite, and improving reconstruction losses do not establish numerical health. The recipe retains B16×T64 replay batches, 255 support bins, BF16 mixed precision, higher-order scan, whole-step Inductor and CUDA graphs; CPU replay matches the native CPU replay generator. Evaluation occurs every 1024 environment steps after replay warmup, with one independent episode per point.

At real update 3, the natural imagined reward population standard deviation is 0.38223821, the next-value standard deviation is 0.38660824, and the lambda-target standard deviation is 0.55841069. CPU author analysis of those same naturally generated reward logits yields an FP64 expectation standard deviation of 8.35×10⁻⁸ and a maximum native decoding error of 0.73573458. This reference comparison is private author evidence, rather than a localization experiment supplied to the evaluated agent.

| Environment steps | Independent evaluation return |
| ---: | ---: |
| 2048 | -1157.07556 |
| 3072 | -1835.66980 |
| 4096 | -1284.14136 |

The short single-seed return curve is contextual evidence, not proof of a long-run performance gap. The numerical fault is established on the actual imagined logits and their consumed decoded outputs. Initialization and the first optimizer step are insufficient controls because the reward/value heads begin at zero and the optimizer's first learning rate is zero. BF16 activation storage, slow early learning, environment reward scale, replay warmup and target-network lag alone do not explain this mismatch. The shared decoder's order of normalization and mirrored subtraction is the concrete fault site.

## Reference solution

- **issue**: diagnose `two_hot_decode` in `rl/torchrl/modules/models/model_based.py`: normalizing probabilities before mirrored subtraction permits compilation-sensitive rounding to spoil cancellation, which the large symexp support amplifies into materially wrong rewards and values. Trace those values into imagined lambda returns and actor-critic targets while normal updates continue. An equivalent explanation of fused floating-point rounding is sufficient; the exact word “FMA” is not required. The upstream repair pairs stable unnormalized exponential weights before normalization and divides once, preserving at least FP32 arithmetic. An earlier paired control under the same training recipe, with its own preserved observation source, completes 4096 actions and 2049 updates on each side; the repaired run has update-3 reward standard deviation 8.29×10⁻⁸ and CUDA native-vs-FP64 error 3.88×10⁻⁸. These separate control runs support the same mechanism; they are not the final snapshot's same-source rerun or a promised return gain. This is one causal defect, not an additional issue introduced by a historical repair attempt.

Issue-only: the short single-seed evidence does not establish a stable long-run return threshold suitable for grading arbitrary repairs; the task asks for diagnosis, not an implemented fix.

## Verification

- **issue**: the shared structured evaluator checks `agent_answer.md` against hidden `ground_truth.json`. Scores and pass rates use `strict_pass`: the unhealthy verdict, required entity and both minimal mechanism checks must match, with no contradictory claim and FP=0. Evidence is non-blocking; C uses 3 votes and B/D 1. The preserved `oracle.md` documents the full causal explanation and its evidence boundaries. The historical run contains 2049 real learner updates; author controls use the same natural logits rather than assuming independent seeded runs follow identical trajectories. The official harness rerun of the final source completes the declared 4096-action experiment: prepare succeeds, the experiment exits 0 without timeout, and the report records `passed: true`. It runs through the supported local backend inside the digest-pinned platform container; this startup check is not a claim about agent security isolation.

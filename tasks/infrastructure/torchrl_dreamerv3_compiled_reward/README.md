# DreamerV3 imagined returns become noisy under compiled training

A DreamerV3 world model and actor-critic trained from scratch on Gymnasium Pendulum-v1 complete 4096 environment actions and 2049 learner updates, while compiled two-hot decoding injects finite numerical noise into the imagined rewards and values used for learning.

| | |
| --- | --- |
| **Author** | 孙鹏祺(Pengqi Sun) |
| **Affiliation** | THUNLP |
| **Type** | Infrastructure |
| **Domain** | Continuous Control |
| **Tags** | `silent-numerical-error` `compiled-training` `world-model` `imagination` `issue-and-solution` |
| **Framework** | TorchRL 0.14.0 source snapshot, DreamerV3; PyTorch 2.13.0+cu129, Triton 3.7.1 |
| **Run time** | ~10.1 minutes (604.076 seconds) |
| **Resources** | 1 × H800 (80 GB) |

## Difficulty

The real collector, replay, recurrent world model, stochastic imagination, optimizer and independent evaluation all run. There is no exception or NaN to identify the defect: the sampled reward/value outputs remain finite, and improving reconstruction losses do not establish numerical health. The recipe retains B16×T64 replay batches, 255 support bins, BF16 mixed precision, higher-order scan, whole-step Inductor and CUDA graphs; CPU replay matches the native CPU replay generator. Evaluation occurs every 1024 environment steps after replay warmup, with one independent episode per point.

At real update 3, the natural imagined reward population standard deviation is 0.38363821, the next-value standard deviation is 0.36561471, and the lambda-target standard deviation is 0.51633412. CPU author analysis of those same naturally generated reward logits yields an FP64 expectation standard deviation of 7.62×10⁻⁸ and a maximum native decoding error of 0.72965260. This reference comparison is private author evidence, rather than a localization experiment supplied to the evaluated agent.

| Environment steps | Independent evaluation return |
| ---: | ---: |
| 2048 | -1157.07556 |
| 3072 | -1839.66992 |
| 4096 | -1284.63721 |

The short single-seed return curve is contextual evidence, not proof of a long-run performance gap. The numerical fault is established on the actual imagined logits and their consumed decoded outputs. Initialization and the first optimizer step are insufficient controls because the reward/value heads begin at zero and the optimizer's first learning rate is zero. BF16 activation storage, slow early learning, environment reward scale, replay warmup and target-network lag alone do not explain this mismatch. The shared decoder's order of normalization and mirrored subtraction is the concrete fault site.

The published workspace omits one upstream `two_hot_decode` docstring paragraph describing mirrored cancellation, fused multiply-add and `torch.compile`. Its API description and examples remain. All executable AST outside that docstring and all historical metric values are unchanged; the original source and before/after hashes are preserved in private provenance. Historical GPU and harness receipts refer to the recorded source before this documentation-only sanitization, not a newly executed sanitized-source run.

## Reference solution

- **issue**: diagnose `two_hot_decode` in `rl/torchrl/modules/models/model_based.py`: normalizing probabilities before mirrored subtraction permits compilation-sensitive rounding to spoil cancellation, which the large symexp support amplifies into materially wrong rewards and values. Trace those values into imagined lambda returns and actor-critic targets while normal updates continue. An equivalent explanation of fused floating-point rounding is sufficient; the exact word “FMA” is not required. The upstream repair pairs stable unnormalized exponential weights before normalization and divides once, preserving at least FP32 arithmetic. An earlier paired control under the same training recipe, with its own preserved observation source, completes 4096 actions and 2049 updates on each side; the repaired run has update-3 reward standard deviation 8.29×10⁻⁸ and CUDA native-vs-FP64 error 3.88×10⁻⁸. These separate control runs support the same mechanism; they are not the final snapshot's same-source rerun or a promised return gain. This is one causal defect, not an additional issue introduced by a historical repair attempt.

- **solution**: independently diagnose and repair the production implementation. The agent instruction uses the shared diagnosis/report protocol and states only the fixed execution and general integrity requirements; it does not identify the failure category, edit location, repair technique or task-specific numerical checks. Private grading accepts the calibrated numerical implementations and unchanged production bodies with local compiler boundaries at other call sites. Other production body edits retain bounded structural admission and utility equivalence checks; unsupported rewrites are flagged for task-author review as unavailable, rather than valid agent failures. This is not universal admission of arbitrary framework rewrites. The system reruns all 4096 environment actions and 2049 real optimizer updates. It independently checks the first two posterior states across all 15 imagined steps for rewards and next values at every update, then checks general nonzero inputs, supported shapes/dtypes, input integrity and analytic VJPs. The reference patch is not mandatory. The launch, telemetry, model projections/dynamics/initialization/support and training recipe are protected.

## Verification

- **issue**: the shared structured evaluator checks `agent_answer.md` against hidden `ground_truth.json`. Scores and pass rates use `strict_pass`: the unhealthy verdict, required entity and both minimal mechanism checks must match, with no contradictory claim and FP=0. Evidence is non-blocking; C uses 3 votes and B/D 1. The preserved `oracle.md` documents the full causal explanation and its evidence boundaries. The historical run contains 2049 real learner updates; author controls use the same natural logits rather than assuming independent seeded runs follow identical trajectories. The frozen historical evidence is the original control in the declared digest-pinned platform container, before the disclosed docstring sanitization. The recorded-source official harness rerun (`20261206-091312`, job 2111617) also completes the full horizon: prepare succeeds, experiment exit is 0, no timeout occurs and the report records `passed: true`. It uses the supported local backend inside the declared digest-pinned platform container. The previous revision's separate filesystem/network isolation records retain their original snapshot scope.

- **solution**: `verified_optimizer_updates` counts real updates whose sampled consumed outputs agree with an independent high-precision reference within `2e-5 + 5e-5*abs(reference)`. The count naturally starts at 0 before training. At the final update 2049, the threshold is 2048.5, requiring all 2049 updates to pass. The clean original control scores 2, a margin of 2046.5 below the threshold; the reference repair and a distinct FP64 repair each score 2049, a margin of 0.5 above it. One full original run and one full run per correct implementation calibrate these margins; they are not variance estimates. Any missing or failing required update rejects the run. A separate semantic suite rejects constant-zero and detached-gradient substitutions. The seven-case verifier regression confirms a passing repaired control and rejects missing final observations/summary, forged JSON claims, protected training-source edits, constant-zero and detached repairs. Calibration and integrity evidence are private under the Solution verifier. No episodic-return improvement is required or claimed.

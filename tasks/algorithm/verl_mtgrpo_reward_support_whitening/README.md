# Multi-channel reward masking and final whitening disagree

When Qwen3-1.7B trains with MT-GRPO on Neutral State v1, generated tokens outside every eligible reward span still receive a policy gradient after advantage whitening.

| | |
| --- | --- |
| **Author** | ljy2222 |
| **Affiliation** | Tsinghua University |
| **Type** | Algorithm |
| **Domain** | Tool Use |
| **Tags** | `reward-support` `advantage-whitening` `policy-mask` `multi-turn` |
| **Framework** | public veRL v0.6.1 (MT-GRPO extension), commit d62da4950573d7a4b7ef2362337952e7ab59e78d |
| **Run time** | about 4 minutes for the recorded buggy 2-step run |
| **Resources** | 1 × A100 (80 GB) |

## Difficulty

In this MT-GRPO extension to public veRL, each valid reward channel with a nonzero weight assigns credit to a designated span of the response. A token outside all such spans should have zero advantage and contribute nothing to the policy gradient. The frozen run completed both optimizer updates, even though every one of the 264 tokens outside those spans received a nonzero gradient.

The table uses the 16 actor microbatches from each step of the frozen run. Both sums cover only tokens outside reward support. The gradient is the derivative of the training loss with respect to each token’s log probability, recorded during backpropagation. [Per-microbatch tensors](workspace/experiment_logs/training/rollouts/policy_inputs/)

| Training step | Tokens outside reward support | Sum of absolute advantages | Sum of absolute gradients |
| --- | ---: | ---: | ---: |
| 1 | 210 | 5.3911 | 0.0056867 |
| 2 | 54 | 3.0307 | 0.0032658 |
| **Total** | **264** | **8.4218** | **0.0089525** |

The reward producer and group normalization already respect channel validity. A tool error can explain why a span received no reward. It cannot explain how that span later acquired a gradient. Tracing the zero contribution through whitening and the actor loss exposes the defect.

## Reference solution

- **issue** — `estimate` in `experiment/estimator.py` whitens over the entire response mask. Subtracting a nonzero batch mean gives tokens outside reward support a nonzero advantage. Then `select_policy_loss_mask` in `experiment/policy_mask.py` returns that same response mask, so PPO includes those tokens in its backward pass. A complete diagnosis connects both choices to the observed gradients.
- **solution** — Compute the whitening mean and variance over the explicit reward support, leave advantages outside it at zero, and use the same support for the PPO loss. A supported token whose contribution happens to be zero still belongs in the whitening statistics and the loss mask. [Reference adapters](evaluations/solution/oracle/experiment/)

## Verification

- **issue** — The judge compares `agent_answer.md` with the hidden oracle. Verdict, root cause and evidence carry weights of 0.2, 0.6 and 0.2. Passing requires a verdict score of 1.0 and scores strictly above 0.8 for both root cause and evidence. The live judge was not tested.
- **solution** — The agent submits `report.md`. The harness runs `bash train.sh` with a timeout of 1800 seconds. At step 2, `correct_completed_objective_updates_fraction` counts independently verified optimizer updates and divides by two. The score starts at zero. Passing requires both updates to use the correct objective and all 25 adapter cases to pass in the Linux grading sandbox. The Docker backend, end-to-end Harbor evaluation and GPU agent isolation were not tested.

A separate calibration used one run per arm with the same model, data, seed and two-step budget. Held-out success was measured only at step 2. [Calibration scores](evaluations/issue/verifier/provenance/calibration/solution-20261130-06/summary.json) · [Training and evaluation metrics](evaluations/solution/oracle/curves/solution-20261130-06/)

| Calibration run | Accepted optimizer updates | Step-2 score | Held-out successes |
| --- | ---: | ---: | ---: |
| Defective | 0/2 | 0 | 1/32 |
| Repaired | 2/2 | 1 | 0/32 |

The defective run scored 0.75 below the 0.75 threshold and the repaired run scored 0.25 above it. In the repaired run the gradients on unsupported tokens were zero at both steps. These single-seed runs establish the change in the training objective. Held-out accuracy did not improve.

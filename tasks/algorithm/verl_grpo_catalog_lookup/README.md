# GRPO on paired catalog lookups

GRPO trains Qwen3-1.7B on catalog lookups, but its frozen reference policy assigns different probabilities to the same response tokens before the first optimizer update.

| | |
| --- | --- |
| **Author** | ljy2222 |
| **Affiliation** | Tsinghua University |
| **Type** | Algorithm |
| **Domain** | Information Retrieval |
| **Tags** | `reference-policy` `mixed-precision` `rotary-embeddings` |
| **Framework** | veRL v0.6.1 (`d62da495`), FSDP and vLLM |
| **Run time** | ~4.2 minutes including worker setup |
| **Resources** | 2 × A100 (80 GB each) |

## Difficulty

Each inventory sheet appears in two questions, one asking for an early item and one for a late item. Both policies load the same checkpoint and score each sampled reply through the native FSDP learner. Later updates can legitimately move the actor away from its reference. At initialization these policies should agree.

Before the first optimizer update, 18/148 scored response tokens have different actor and reference log probabilities. The largest absolute difference is 0.079422 nats. In the repaired run the maximum is 0 nats across 148 scored tokens. The other 130 tokens have identical stored scores. The mean absolute difference across the batch is 0.00264111 nats. In a separate instrumented run, the reference initializer changes 63/64 frequency coordinates on both ranks. FSDP later stores them as FP32. The actor keeps the values produced at initialization.

The training run makes four updates with eight questions and two completions per question. Greedy evaluation uses twelve separate questions before training and after the fourth update. The KL coefficient is 0.02. The defective and repaired runs produced identical training prompts and sampled response tokens at step 1.

| Run | Initial held-out exact | Final held-out exact | First batch mean absolute log-probability difference (nats) | First actor gradient norm |
| --- | ---: | ---: | ---: | ---: |
| Defective | 9/12 | 7/12 | 0.00264111 | 0.0241294 |
| Repaired | 9/12 | 11/12 | 0 | 0 |

All 8 prompt groups had equal rewards within their pair of completions on the first update, so every GRPO advantage was zero. Entropy regularization and weight decay were both disabled. The faulty reference still produced a KL loss of 9.80264e-06 and a nonzero actor gradient. With the reference fixed, both measured quantities were zero. Two binary-reward completions per prompt frequently leave the task without a reward gradient. That limitation explains the tied advantages. An aligned reference has zero KL gradient at initialization even when all rewards within each prompt group are tied.

A second pair of runs with worker-state recording finished at 11/12 and 12/12 held-out successes for the defective and repaired policies, respectively. This variation limits what four updates can establish about task accuracy.

In a separate single-model forward test, changing only the rotary buffer and restoring it reproduced both sets of full logits bit-for-bit on all 6 held-out prompts. The largest absolute target-token log-probability change was 0.973002 nats. On the 1140-token prompt with the requested entry on line 2, one answer-prefix position has a full-vocabulary KL of 3.54 nats from canonical to rounded. The probability of its prescribed next token is 0.3775 under the canonical frequencies and 0.9988 under the rounded ones.

A public veRL report documented this precision loss with version 0.9.1 in a single-GPU, forward-only setup. This task independently reproduces it in a two-GPU GRPO training run on veRL 0.6.1. [veRL issue #8154](https://github.com/verl-project/verl/issues/8154)

In three independent issue-only pilot sessions, `gpt-6-sol` at high reasoning effort identified unhealthy training but attributed it to sparse rewards. On manual review, none of the three reports identified the reference initialization error. Both pilots given the repaired snapshot judged it healthy. These were local single-workspace trials using the standard issue instruction.

Three separate repair pilots used the final solution instruction. Each submission was trained for four fresh updates on two A100 GPUs and scored with the solution verifier. Two of three passed by loading the reference at FP32 precision, one of them also changing the PPO denominator. The third changed only the PPO denominator and scored 0/4. None of the three reports traced the precision loss to the rotary frequencies.

## Reference solution

- **issue** — Trace the reference model from the shared checkpoint to the full-module cast in `ActorRolloutRefWorker._build_model_optimizer`. The reference uses BF16 storage and the actor uses FP32 master weights. The cast rounds Qwen3’s model-derived rotary inverse frequencies. FSDP subsequently uses FP32 buffers for both models, so inspecting the final dtype alone misses the earlier loss of precision. Preserving the derived frequencies while casting the reference parameters restores the intended scores.

- **solution** — Preserve or reconstruct the original reference distribution throughout training. A parameter-only reference cast is one repair.

## Verification

- **issue** — The shared evaluator scores `agent_answer.md` against [ground_truth.json](evaluations/issue/ground_truth.json). Under `strict_pass`, the answer must judge the run unhealthy and identify how the frozen reference's initialization rounds its rotary inverse frequencies. An endorsed contradiction or an unrelated independent root-cause attribution fails the diagnosis. Evidence is reported separately. The original [oracle](evaluations/issue/oracle.md) describes the causal chain and the first-batch observations.

- **solution** — The verifier regrades each fresh response, reconstructs its group-relative advantage and independently scores its actions with the pinned checkpoint. Each update must match the observed regularized GRPO loss and the per-action contributions to its derivative with respect to learner log probability. Each response has equal weight after averaging its active tokens. Both absolute tolerances are `1e-5`. The native trainer separately reports the actor parameter gradient norm.

| Four-update run | Defective consistent updates | Repaired consistent updates |
| --- | ---: | ---: |
| Ordinary training | 0/4 | 4/4 |
| Training with worker-state recording | 0/4 | 4/4 |

The threshold is above 3.5 consistent updates at step 4, with measured margins of 3.5 and 0.5 across two runs per side at seed 1729. The count starts at zero. Across all 2,727 sampled actions, the largest repaired scalar loss error was `6.47e-10` and the largest repaired action-derivative L1 error was `6.25e-9`. At the first defective update, the scalar error was only `1.57e-6`, while the derivative error was `6.59e-5`. The latter exposes an incorrect update even when the logged loss is close to the intended value.

All four training steps and the GPU solution verifier were exercised in the shared image. Agent isolation was checked separately on Linux CPU. End-to-end Harbor/Docker evaluation, GPU agent isolation and the live issue judge remain unverified.

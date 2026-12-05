# GRPO rollout and training length disagreement

During GRPO training on AIME 2024, the trainer counted every answer from Nemotron 4B as exactly 16,384 tokens long, even when the model had already finished answering.

| | |
| --- | --- |
| **Author** | Yong Yan |
| **Affiliation** | Tsinghua University |
| **Type** | Algorithm |
| **Domain** | Math RL |
| **Tags** | `rollout-accounting` `token-credit` |
| **Framework** | veRL, vLLM 0.24.0 |
| **Run time** | 13 min 17 s in the harness training phase |
| **Resources** | 1 GPU |

## Difficulty

The model sampled four answers per problem. Each batch contained eight problems, and the scorer found both correct and incorrect answers. Yet the training log reported the maximum response length for every answer in both batches.

| Training step | Correct answers | Mean tokens in exported text | Answers with text below the cap | Mean tokens counted by trainer |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 14/32 | 7,368.53 | 25/32 | 16,384 |
| 2 | 12/32 | 9,764.97 | 20/32 | 16,384 |

The text lengths come from re-encoding the exported answers, which omit special tokens. A separate archived generation preserves the exact token IDs: the engine returned 2,911 tokens for a correct answer, while the trainer counted 16,384. Understanding how the score could still be correct requires following that answer through both grading and the policy update.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. In regular sampled rollout, when the response mask is built by scanning for checkpoint EOS ID 2 while generated chat responses terminate with token ID 11, vLLMRollout.generate_sequences fails to recognize the true response boundary and leaves padded positions valid. When padded positions remain valid in the response mask, GRPO places the nonzero outcome reward and broadcasts the centered advantage through those positions, causing the token-mean objective to assign credit beyond the actual returned response. Independent defects are scored separately in `defect_recall`; evidence does not gate `core_pass`.

## Provenance

The vendored rollout code is the recorded behavior of the pinned OPQAD veRL fork at the commit listed in `evaluations/issue/verifier/provenance/source_manifest.json`; the checkpoint-versus-chat-tokenizer EOS mismatch it exhibits is not claimed to be a bug in upstream huggingface/verl. The controlled replay figures below are author-side measurements; only the shipped logs, rollouts, and engine records are agent-verifiable evidence.

## Verification

The official harness completed both GRPO updates. In a controlled replay of the 2,911-token answer, the score stayed at 1 under both masks. Using the returned length moved the reward from position 16,384 to position 2,911. For two answers to the same problem, one correct and one incorrect, the original mask gave 6,521 padding positions a nonzero gradient with respect to token log probability. The length-based mask reduced that count to zero.

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `core_pass`: correct verdict, all required defect entities and mechanisms,
  and no endorsed contradictory claim. C uses 3 votes; B/D use 1. Evidence is
  non-blocking; `strict_pass`, `defect_recall` and `tiered_score` remain diagnostic.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.

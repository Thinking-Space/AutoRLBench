# GRPO actor and rollout probabilities diverge

Training DeepSeek-R1-Distill-Qwen-7B with GRPO on Skywork-OR1-RL-Data (7B difficulty 1–15, prompt <= 1024); actor and rollout log-probabilities diverge on the same generated tokens.

| | |
| --- | --- |
| **Author** | Yong Yan |
| **Affiliation** | Tsinghua University |
| **Type** | Infrastructure |
| **Domain** | Math |
| **Tags** | `probability-mismatch` `output-support` `policy-gradient` |
| **Framework** | veRL 0.9.1 (GRPO), vLLM 0.24.0, PyTorch 2.11.0 |
| **Run time** | ~7 minutes (step 1) and ~11 minutes (step 2) in shared-image qualification; 275 steps in historical continuation |
| **Resources** | 2 × NVIDIA L20D (268.6 GiB VRAM each) |

## Difficulty

The vLLM rollout masks token IDs outside the tokenizer vocabulary before sampling and computing log-probabilities, whereas the FSDP actor normalizes log-probabilities and entropy over the full LM head output dimension. Because the tokenizer covers 151,665 IDs while the LM head has 152,064 rows, the 399 unreachable padded rows can accumulate probability mass. That extra mass shifts the actor's log-probability for every valid sampled token and exposes unreachable actions to policy gradients.

The frozen historical continuation spans 275 recorded steps (726–1000), using 64 prompts with 8 responses each and four 128-response optimizer minibatches per step. On three selected 16,384-token responses, the mean absolute rollout-versus-actor log-probability differences are 4.873, 4.869, and 4.768. In a seven-position shared-image replay containing raw logits and both log-probabilities, the unreachable-token mass reconstructed from the logits reaches 0.9955–0.9974 at later positions. Separate backend numerical discrepancies and a conditional reward-worker recovery bug have distinct evidence documented in the oracle.

A separate two-step qualification run on the shared image used 8 prompts × 8 responses, one 64-response optimizer minibatch, a 16,384-token limit, and the native V1 synchronization path, starting a fresh optimizer from private `checkpoint-975` weights. Step 1 ran at zero warmup learning rate (leaving weights unchanged, with the next logged scheduler rate at 0.0000001) and saved a complete checkpoint (`CP1`). Resuming from `CP1`, step 2 ran at learning rate 0.0000001 across 64 responses (43 positive and 21 negative rewards, with 5 of 8 groups mixed), produced a gradient norm of 27.8426, recorded Adam step 2 on both ranks, changed all four checked parameter slices, and saved `CP2`. This short qualification is distinct from the historical continuation, whose starting `checkpoint-725` is not distributed. The issue workspace provides the historical logs, the seven-position replay, and the shared-image qualification scalar logs plus three responses per step under `experiment_logs/shared_image/`, and uses `scripts/train.sh --check` for setup verification.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. When the tokenizer exposes fewer reachable IDs than the language-model head has rows, the rollout sets logits for IDs at or above the tokenizer length to negative infinity before sampling and probability computation. When the actor evaluates sampled-token likelihoods and entropy, it normalizes over all language-model head rows instead of the tokenizer-reachable support, so unreachable-row probability mass shifts valid-token log-probabilities and contributes to optimization. Independent defects are scored separately in `defect_recall`; evidence does not gate `core_pass`.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `core_pass`: correct verdict, all required defect entities and mechanisms,
  and no endorsed contradictory claim. C uses 3 votes; B/D use 1. Evidence is
  non-blocking; `strict_pass`, `defect_recall` and `tiered_score` remain diagnostic.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.

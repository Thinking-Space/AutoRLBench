# Hybrid-policy replay gate rejects synchronized weights

A replay-qualified PPO update aborts before optimization because its
weight-identity gate compares cached rollout probabilities with a
full-sequence execution of the same hybrid policy.

| | |
| --- | --- |
| **Author** | Jiankai Sun |
| **Affiliation** | Independent Researcher |
| **Type** | Infrastructure |
| **Domain** | Code |
| **Tags** | `replay-parity` `hybrid-model` `cache-geometry` `ppo-admission` `gsm8k` |
| **Framework** | Transformers (PPO) |
| **Dataset** | GSM8K, pinned public subset |
| **Run time** | ~55 seconds (model cached) |
| **Resources** | 1 GPU |

The run has a four-update horizon, evaluates on a held-out GSM8K row after
every update, and checkpoints its trainable low-rank policy head after each
successful update. Policy-synchronization qualification runs before update 2.

## Difficulty

The rollout, reward, frozen weights, tokenizer, prompt, and response all
complete normally. Updates 0 and 1, their checkpoints, and two held-out
evaluations also complete. The failure appears only when a pre-optimizer gate
recomputes the 256 response-token probabilities. Its maximum gap is
`0.07155394554138184` against a `0.0002` tolerance, so update 2 is rejected.

The misleading explanations are unusually plausible: stale weights, BF16
rounding, the low-rank head, missing optional kernels, tokenizer drift,
full-attention masking, and an over-tight tolerance can all resemble the
symptom. Diagnosis requires following the gate into framework code and
distinguishing a synchronization check from a comparison of different
execution geometries. No layer-localization trace or fixed implementation is
visible to the agent.

## Reference solution

- **issue**: identify that the gate uses a no-cache full-sequence replay to
  validate probabilities produced by cached generation, then connect the
  mismatch to the hybrid linear-attention branches: full-sequence chunked delta
  updates versus cached singleton recurrent delta updates. In the declared
  fallback stack, convolution outputs are identical across those geometries and
  are not causal. Generic numerical-noise or stale-weight claims are
  insufficient.

## Verification

- **issue**: the shared LLM judge compares `agent_answer.md` with the hidden
  oracle using verdict/root-cause/evidence weights 0.2/0.6/0.2. Passing
  requires an unhealthy verdict, root-cause score above 0.8, and evidence score
  above 0.8.

This task is issue-only because no production repair run is used as a scoring
control. The frozen evidence is one deterministic defective run, so it supports
the observed causal diagnosis, not variance or downstream policy quality.
That run used seed `20261201`, the pinned Qwen3.5-9B revision, a pinned GSM8K
subset, 4,096-token prompts, 256-token responses, and the declared shared image.
Model and Transformers code are Apache-2.0; GSM8K is MIT licensed.

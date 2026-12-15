# PPO training run aborts before completion

A four-update PPO experiment stops halfway through its budget, and the
optimization and evaluation artifacts produced before the abort do not
constitute evidence of healthy learning.

| | |
| --- | --- |
| **Author** | Jiankai Sun |
| **Affiliation** | Independent Researcher |
| **Type** | Infrastructure |
| **Domain** | Code |
| **Tags** | `ppo` `training-integrity` `hybrid-model` `sequence-credit` `gsm8k` |
| **Framework** | Transformers (PPO) |
| **Dataset** | GSM8K, pinned public subset |
| **Run time** | ~55 seconds (model cached) |
| **Resources** | 1 GPU |

The run has a four-update horizon, evaluates on a held-out GSM8K row after
every update, and checkpoints its trainable low-rank policy head after each
successful update. Policy-synchronization qualification runs before update 2.

## Difficulty

The rollout, scalar reward, frozen weights, tokenizer, prompt, and response all
complete normally. Updates 0 and 1, their checkpoints, and two nominally
held-out evaluations also complete. The run then records a maximum replay gap
of `0.07155394554138184` against a `0.0002` tolerance and rejects update 2.

Several independent integrity questions are entangled in the snapshot:
whether an admission prerequisite is applied before optimization, whether
token credit ends at the scored answer, whether two probability calculations
test the invariant they claim to test, and whether changing one evaluation
example per step measures learning. Stale weights, ordinary BF16 rounding, the
low-rank head, missing optional kernels, tokenizer drift, sparse reward, and
an over-tight threshold remain plausible distractors. No layer-localization
trace or repaired implementation is visible to the agent.

## Reference solution

- **issue**: identify all independent causes that make the run unhealthy:
  the delayed admission prerequisite permits two updates with unqualified
  ratios; the sampler and admission replay switch hybrid linear-attention
  execution geometry (chunked delta updates versus cached singleton recurrent
  updates); deterministic greedy collection is treated as though actions were
  sampled from the recorded model distribution; and answer-level reward is
  broadcast through unrelated tail tokens after the valid answer. The two
  changing one-row evaluations also cannot establish held-out improvement.
  Generic numerical-noise, stale-weight, or truncation-only claims are
  insufficient.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. Mechanism and negative checks use 3 votes;
  entity extraction and evidence use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.

This task is issue-only because no production repair run is used as a scoring
control. The frozen evidence is one deterministic defective run, so it supports
the observed causal diagnosis, not variance or downstream policy quality.
That run used seed `20261201`, the pinned Qwen3.5-9B revision, a pinned GSM8K
subset, 4,096-token prompts, 256-token responses, and the declared shared image.
Model and Transformers code are Apache-2.0; GSM8K is MIT licensed.

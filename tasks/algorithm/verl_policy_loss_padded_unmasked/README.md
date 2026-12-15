# verl_policy_loss_padded_unmasked

Recorded veRL GRPO case, with a SHA-pinned reproducible data preparation stage and issue evaluation protocol. Source readiness: validated; container build and GPU acceptance remain deferred at the user's request.

| | |
| --- | --- |
| **Author** | Pengyi Li |
| **Affiliation** | FusionBrain Lab |
| **Type** | Algorithm |
| **Domain** | Math |
| **Tags** | `policy-loss` `padded-tokens` `unmasked-objective` `entropy-collapse` |
| **Framework** | verl 0.6.1 (GRPO), torch 2.8.0 / vLLM 0.11.0 / FA 2.8.3 / Transformers 4.57.1, with recorded compatibility patches |
| **Run time** | ~60.5 hours |
| **Resources** | 8 GPU |

## Difficulty
This case restores a declared standard-GRPO target. Sequence-sum objectives are not universally wrong. The original mask-only runs retain their original role in reviewer metadata. Restoring the chosen target changes normalization, clipping, and (for retained-padding cases) forward mode; this is not a single-mask causal intervention.
The staged workspace includes a declared benchmark target contract, added during packaging, to distinguish comparison against standard GRPO from universal claims about alternative algorithms.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.
- **issue**: Verdict `unhealthy`. When the luspo_token objective calls compute_policy_loss, multiplying each per-token loss by the full response length and averaging the resulting padded tensor without response_mask causes padded positions to contribute to the policy objective with response-length-dependent scaling. When actor_rollout_ref.model.use_remove_padding is false, the full padded tensor enters the policy loss instead of an unpadded tensor. All independent defects must be diagnosed; evidence does not gate the Issue pass.

## Verification
- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. Mechanism and negative checks use 3 votes;
  entity extraction and evidence use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
## Remaining acceptance checks
Container build, eight-GPU partitioning and fresh container/GPU reruns have NOT been performed. The historical run used two physical nodes; the one-host/two-logical-node portability mode has only CPU Ray-node isolation validation. Use an external two-node Ray cluster to preserve physical topology. Live LLM diagnosis judging has not been run. A current upstream generic GPU-stage unit test has a known prepare-stage expectation mismatch; see the preserved regression note. Benchmark acceptance and seven independently countable contributions remain maintenance decisions.

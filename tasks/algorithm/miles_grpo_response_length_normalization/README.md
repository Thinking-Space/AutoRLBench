# Response-length normalization bias in group-centered GRPO

Training Qwen3-4B-Base with group-centered GRPO on DAPO-Math-17k. Response-mean loss aggregation is associated with weak reward improvement and a period of reward regression in this setting. Switching to global token-mean aggregation improves training reward.

| | |
| --- | --- |
| **Author** | Xinyue Tan |
| **Affiliation** | ShanghaiTech and THUNLP |
| **Type** | Algorithm |
| **Domain** | Math |
| **Tags** | `policy-loss` `loss-normalization` `length-bias` |
| **Framework** | Miles (GRPO), Megatron-LM, SGLang; Miles `8f3614c`, Megatron-LM `37f9161`, SGLang `d218d6c` |
| **Run time** | ~93 minutes |
| **Resources** | 4 × A800 (80 GB) |

## Difficulty

All 25 training updates complete, but mean reward falls from 0.130078 (steps 0-4) to 0.075391 (steps 10-14). At step 12, incorrect responses are longer on average in 19 of 23 mixed-reward groups (82.6%).

Response-mean loss assigns each valid token a coefficient of A_i/(B L_i), compared with A_i/sum_j L_j under token mean, where A_i is the response advantage, L_i its valid token count, and B the number of responses in the batch. This inverse-length weighting can weaken per-token corrective updates on long negative-advantage responses.

Reconstructing advantages from the original rollout batches gives the following ratios of total absolute negative to positive token coefficients:

| Rollout step | Response mean | Token mean (same samples) |
| --- | ---: | ---: |
| 0 | 1.00 | 1.33 |
| 12 | 1.00 | 2.34 |
| 24 | 1.00 | 1.64 |

The step-12 difference persists when truncated responses are excluded (0.95 vs. 1.97, with original advantages retained). These are loss coefficients, not actual parameter gradients.

Changing only the loss aggregation to token mean yields:

| Mean training reward | Response mean | Token mean |
| --- | ---: | ---: |
| Steps 0-4 | 0.130078 | 0.137109 |
| Steps 10-14 | 0.075391 | 0.194141 |
| Steps 20-24 | 0.109375 | 0.269922 |

The single-seed comparison supports the aggregation diagnosis for this workload, rather than a general claim against response mean.

## Reference solution

- **issue**: identify response-mean policy-loss aggregation (`run.sh` omits `--calculate-per-token-loss`; the native effective configuration records `calculate_per_token_loss=False`). Explain how inverse-response-length normalization reduces the relative per-token corrective weight of long negative-advantage responses, linking this mechanism to the observed length-advantage association and reward regression. Global token-mean aggregation is a reasonable intervention.

## Verification

The diagnosis workspace uses native launch settings, recorded logs, per-step metrics and sampled rollouts; author-side summaries are retained in verifier provenance.

- **issue**: the shared structured evaluator checks `agent_answer.md` against hidden `ground_truth.json`. Scores and pass rates use `strict_pass` (including FP = 0); evidence is non-blocking. C uses 3 votes, B/D 1. Original `oracle.md` is preserved.

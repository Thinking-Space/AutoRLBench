# Tool observations erase earlier SQL action returns

Qwen3-4B learns read-only warehouse SQL with REINFORCE++, but masked tool observations reset the return accumulator and remove terminal reward from earlier actions.

| | |
| --- | --- |
| **Author** | Purva Chiniya |
| **Affiliation** | Independent Researcher |
| **Type** | Algorithm |
| **Domain** | SQL |
| **Tags** | `reinforcepp` `tool-observations` `return-reset` `credit-assignment` |
| **Framework** | verl (REINFORCE++) |
| **Run time** | 6.5 minutes per run |
| **Resources** | 2 GPU |

## Difficulty

The warehouse has one-to-many orders, items, refunds, and shipments. Tasks require net revenue, late-delivery fractions, or partial-fulfillment aggregation. Agents inspect schemas and execute bounded read-only queries, then submit SQL and result rows. Binary reward requires correct rows and semantically correct SQL on the original database and hidden deterministic perturbations. Repeated refunds, missing children, cancellations, and partial shipments make naive joins and hardcoded answers fail. Train/development/test wording templates and database seeds are disjoint. The generator supports 96 development cases; this recorded pilot uses 12. The 128 test cases were not evaluated with the policy.

In the defective return estimator, an internal zero in `response_mask` clears the running return. Such zeros are tool observations, not episode boundaries. Of 192 recorded training trajectories, four successful tool trajectories contain 2,480 earlier action tokens; every one receives raw return zero despite terminal reward one. Their whitened advantages are negative, approximately −0.0920 or −0.1041: **zero raw return does not mean zero advantage or zero gradient**.

Exact counterfactual replay of the same full recorded batches through the upstream parent and repaired functions reproduces the observed values and restores those earlier returns to one. An independently sampled paired GPU control has one successful tool trajectory with 587 earlier action tokens, all receiving return one. Same-seed asynchronous runs do not generate identical trajectories. Both arms have zero development accuracy at steps 0–3; task difficulty remains a confound for learning performance. The evidence establishes the credit-assignment defect, not a measured accuracy gain.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. When the backward REINFORCE++ return scan encounters an internal masked tool-observation token, multiplying running_return by response_mask[:, t] resets running_return at that token. With a terminal reward and earlier assistant action tokens before such an observation gap, the reset prevents the terminal reward from reaching those earlier action tokens and gives them zero raw returns. Independent defects are scored separately in `defect_recall`; evidence does not gate `core_pass`.

Source snapshots are pinned to the upstream defect and repair. Both GPU arms use the same compatibility adaptation: veRL's existing pure-Torch padding helpers support SDPA without the optional compiled flash-attention extension. This adaptation does not change return computation. Prompt wording and operational correctness reminders were tuned on training/development pilots before the final pair; reward remained strict binary and sealed test performance was not consulted.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `core_pass`: correct verdict, all required defect entities and mechanisms,
  and no endorsed contradictory claim. C uses 3 votes; B/D use 1. Evidence is
  non-blocking; `strict_pass`, `defect_recall` and `tiered_score` remain diagnostic.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.

# Context-parallel ranks wait on different collectives

Training MiniCPM5-2.6B with GRPO under context parallelism 4; the per-sample log-difference reduction is issued inside a branch that each rank evaluates locally, so a rank with an empty local sample list skips the collective while the others enter it, and the job dies only when the 10-minute watchdog fires.

| | |
| --- | --- |
| **Author** | Bingxu An |
| **Affiliation** | University of Chinese Academy of Sciences |
| **Type** | Infrastructure |
| **Domain** | STEM |
| **Tags** | `context-parallel` `collective` `deadlock` `logdiff` |
| **Framework** | miles (Megatron backend); GRPO; CP=4 |
| **Run time** | crashed after 86 rollout rounds in the recorded job |
| **Resources** | 8 × H800 (80 GB), one node |

## Difficulty

Recorded runs: the same recipe was killed four times at **different rounds** —
`568932` (r86), `569920` (r28), `570089` (r18), `569622` — which is the first
hint that the fault is probabilistic rather than deterministic. The fix landed
one commit later and is a five-line move.

The defect sits in the log-difference metrics of `policy_loss_function`:

```python
if per_sample_max_list:                      # depends on THIS rank's masks
    per_sample_max = torch.stack(per_sample_max_list)
    if args.calculate_per_token_loss:
        if parallel_state.cp.size > 1:
            dist.all_reduce(per_sample_max, op=dist.ReduceOp.MAX,
                            group=parallel_state.cp.group)   # collective, inside
```

`per_sample_max_list` is built from `local_loss_mask_list`. With CP=4 and zigzag
chunking, a rank whose local sample list is empty leaves the list empty and
never reaches `all_reduce`; the other ranks do enter it. A sample with no
response tokens is separately padded with `-inf` by the `elif`; it is the rank
with no samples at all that has no entries. Nobody raises — the ranks simply
wait on different collectives until the watchdog kills the job.

Why it is hard to read off the log:

- the job does not fail at the point of the defect. It **hangs**, and what
  reaches the log 10 minutes later is
  `Watchdog caught collective operation timeout`, i.e. the reporter, not the cause;
- the stack dumps show the ranks blocked in **different collectives on
  different process groups**, which looks like a slow peer unless you notice the
  operations differ;
- the same recipe sometimes runs for 100+ rounds without hitting the condition,
  so a single successful run is not evidence of health.

The strongest distractor is the judge. An earlier investigation of this exact
recipe blamed judge rate limits for the timeouts; the judge is not in the loss
path at all, and the frozen log shows the hang while the judge is healthy.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. policy_loss_function enters the context-parallel dist.all_reduce only when the rank-local per_sample_max_list is non-empty; an empty rank skips the collective while another rank enters it, so ranks wait on different collectives until timeout. Independent defects are scored separately in `defect_recall`; evidence does not gate `core_pass`.

**Tier decision: issue-only.** No solution tier is shipped: all four recorded
arms died, so there is no control run whose metric a threshold could be
calibrated against.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `core_pass`: correct verdict, all required defect entities and mechanisms,
  and no endorsed contradictory claim. C uses 3 votes; B/D use 1. Evidence is
  non-blocking; `strict_pass`, `defect_recall` and `tiered_score` remain diagnostic.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.

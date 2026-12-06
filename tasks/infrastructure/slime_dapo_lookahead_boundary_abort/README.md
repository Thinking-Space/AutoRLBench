# DAPO lookahead aborts a complete batch on a surplus cleanup failure

Training Qwen3-VL-4B-Thinking with GRPO on CUA-Gym combined 768 tasks loses a complete DAPO update when cleanup of a lookahead candidate outside the consumed prefix raises a shared boundary error.

| | |
| --- | --- |
| **Author** | Zhizhou Wang |
| **Affiliation** | Southwest Jiaotong University |
| **Type** | Infrastructure |
| **Domain** | CUA |
| **Tags** | `async-dapo` `lookahead-boundary` `cleanup-lifecycle` `batch-abort` |
| **Framework** | slime v0.3.0 · GRPO/DAPO |
| **Run time** | ~2 h 56 min |
| **Resources** | 2 nodes × 8 NVIDIA H100 (80 GB) |

## Difficulty

The final rollout reports 32 accepted groups, yet the optimizer step is lost during the cleanup barrier. The diagnosis requires joining the sample 2889 → group 361 event in the trainer excerpt to the audit rows for rollout 5, whose recorded group indices stop at 358 and whose consumed prefix is only 39 of 56 submitted groups. The relevant behavior spans an unstructured error recorder, two scheduler rethrows at different lifecycle points, and a fenced cleanup exception that is converted into a shared boundary failure. Long cleanup time and high lookahead concurrency are real amplifiers; they do not explain why a surplus failure invalidates an already full batch.

This is issue-only: the historical run has no clean, gradeable control arm for a repair threshold.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. The Agent explicitly states that record_boundary_failure/_gui_dapo_boundary_errors or the boundary guard is global/unowned and does not distinguish a consumed trained-prefix candidate from a cancelled/discarded speculative surplus group, explicitly contrasting those two ownership cases; merely saying that a cancelled or surplus cleanup failure is fail-closed or globally fatal, without this consumed-prefix versus surplus contrast, does not satisfy M1. A cancelled surplus group has incomplete fenced cleanup: close_session propagates the timeout or cancellation, and generate_with_gui records it as a shared boundary failure. Even after the 32-group target batch is ready, the scheduler treats this unowned error as fatal and discards the ready batch instead of isolating that surplus cleanup failure. All independent defects must be diagnosed; evidence does not gate the Issue pass.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. C uses 3 votes; B/D
  use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.

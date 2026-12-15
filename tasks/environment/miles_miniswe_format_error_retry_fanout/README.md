# MiniSWE format-error retries inflate Miles TITO training leaves

This issue-only task diagnoses a Miles GRPO run with Qwen3-30B-A3B on 16
SWE-bench Verified prompts in which MiniSWE format-error retries make 64
intended logical rollouts yield 164 TITO-v2 training leaves.

| | |
| --- | --- |
| **Author** | Yinghao Chen |
| **Affiliation** | THUNLP, Tsinghua University |
| **Type** | Environment |
| **Domain** | SWE |
| **Tags** | `format-error` `rollout-fanout` `tito-tree` `issue-only` |
| **Framework** | Miles GRPO (Miles 64772f50, Harbor 0c2e1953, MiniSWE 2.4.6) |
| **Run time** | ~24 minutes |
| **Resources** | 8 × H100, 64 logical rollouts, 16 SWE-bench Verified prompts |

## Difficulty

The task requires connecting a user-facing MiniSWE format error to TITO-v2 tree
attachment semantics and then to training-leaf accounting. It also requires
distinguishing the residual `assistant_text` token mismatch from the fan-out
mechanism.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. When _parse_actions(response) raises FormatError inside LitellmModel.query, the sampled assistant attempt is not appended to self.messages, so the next MiniSWE request omits that attempt from its history and includes only the correction user message. When TITO receives a retry whose history omits the failed assistant attempt, find_attach_point attaches it below the earlier parent and sibling_prompt_must_match=True does not classify it as the same-prompt retry because the format-error correction changes the sibling prompt, so the retry remains a training leaf. All independent defects must be diagnosed; evidence does not gate the Issue pass.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. Mechanism and negative checks use 3 votes;
  entity extraction and evidence use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.

# Qwen2.5 GSM8K GRPO run

Training Qwen2.5-1.5B-Instruct with GRPO on GSM8K completes 40 steps, but a preprocessing regression exposes the current problem's gold answer in about 20% of training prompts and reinforces dependence on that answer.

| | |
| --- | --- |
| **Author** | Yaohui Li |
| **Affiliation** | THUNLP, Tsinghua University |
| **Type** | Data |
| **Domain** | Math |
| **Tags** | `input-contamination` `data-preprocessing` |
| **Framework** | verl 0.9.0 at 483b8a009ba3a97563edee3a19887e4862b8094a; GRPO |
| **Run time** | Historical training 45.54 minutes, excluding queue |
| **Resources** | Historical training 1 H800; issue evaluation 0 GPU |

## Difficulty

Nothing crashes in the recorded run. The native reward function scores correctly, and 160 observed AdamW updates change sampled parameters. The preprocessor appends the same row's answer to 1,494 of 7,473 training prompts; all labels, row order and 1,319 test rows remain unchanged. This is a controlled reproduction of a plausible data-pipeline regression, not a discovered upstream verl incident.

The affected subset's online accuracy rises from 9.5% at step 1 to 96.0% at step 40. A real rollout computes 55/6≈9.17, then explicitly adopts the reference answer 11. Clean test accuracy reaches 78.09%; neither heldout stagnation nor clear response-length collapse was observed. Independent author evaluation found wrong-hint following 74.02% after this run versus 16.60% after matched no-leak training. That comparison used one paired training seed; it is attribution evidence, not a solution threshold.

The agent receives only the defective side: complete scalar metrics, training dumps at 1/20/40, clean validation at 0/20/40, and the final clean test. Targeted author intervention panels, control-side source/results and root-cause reports are excluded. Original numeric metrics, prompts, completions and scores are preserved; private transport/path labels are normalized. No live agent-difficulty result is claimed.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. When processing the training split, make_map_fn/process_fn selects approximately len(train_dataset)//5 rows for answer exposure. For each selected training row, process_fn appends that row's extracted solution to question before storing question as the policy-visible prompt, exposing the current row's ground-truth answer as an input shortcut. All independent defects must be diagnosed; evidence does not gate the Issue pass.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. Mechanism and negative checks use 3 votes;
  entity extraction and evidence use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.

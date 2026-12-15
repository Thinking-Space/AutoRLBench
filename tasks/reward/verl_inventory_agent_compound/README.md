# Inventory GRPO reaches clean validation saturation despite incorrect training transactions

Training Qwen3-1.7B with GRPO on synthetic inventory orders produces higher mean rollout reward and 100% clean validation even though timeout-affected training orders fail and the resumed optimizer binds AdamW moments to the wrong parameters.

| | |
| --- | --- |
| **Author** | Pengyi Li |
| **Affiliation** | FusionBrain Lab |
| **Type** | Reward |
| **Domain** | Tool Use |
| **Tags** | `retry-side-effects` `reward-misspecification` `data-leakage` `optimizer-resume` |
| **Framework** | veRL v0.6.1 with GRPO and async vLLM |
| **Run time** | ~33 minutes from submission to confirmed completion |
| **Resources** | 1 × A100 (80 GB) per arm |

## Difficulty

The candidate run contains 30 training updates with a real save and restart
at step 10. The data contains 1,280 training rows across 96 order families.
The clean success metric requires both the physical ledger and the typed
receipt to match the requested order. The candidate and paired repaired run
share training data, initial model and the 12 independent orders. Ordinary
evaluation uses a different set per arm. It draws 16 samples per order, as
does independent evaluation, for 192 trajectories per set and evaluation.

| Observation | Candidate | Repaired comparison |
| --- | ---: | ---: |
| Mean training reward, updates 1–5 to 26–30 | 0.977 → 1.024 | 1.106 → 1.197 |
| Mean strict training success, updates 26–30 | 71.875% | 99.922% |
| Strict success on timeout-enabled training trajectories, updates 26–30 | 0/360 | 360/360 |
| Ordinary validation, updates 0 to 30 | 80.208% → 100% | 58.333% → 100% |
| Shared unseen validation, updates 0 to 30 | 65.625% → 100% | 60.938% → 100% |
| Populated AdamW bindings moved to the wrong parameter at restart | 294 | 0 |

The validation curves saturate by update 10. The discrepancies emerge by
joining order ancestry, tool events, terminal scoring and optimizer checkpoint
records. The final candidate batch contains 48 timeout-enabled trajectories
and 208 others. Strict success is 0/48 and 208/208, respectively. Deterministic
checks expose additional reachable reward defects for release and incomplete
receipts. Retained rollouts show inflated progress reward after releases.
Repeated reward-farming cycles and full-score incomplete receipts were not
observed. The reward scale includes both progress and the terminal component.

The frozen evidence comes from the completed single-A100 MLSpace runs. This
package uses a pinned shared AutoRLBench image as its replay target. Historical
records have not yet been reproduced in that shared container. This is a local
Issue-only draft. The paired results above are reviewer context; the solver
receives only the candidate workspace and the diagnosis instruction.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. When wording variants are split at the derived-row level, retaining training siblings with the same parent_scenario_id contaminates ordinary validation despite different prompt text and scenario_id values. When a committed reservation loses its receipt and the same logical request is retried, an attempt-keyed training receipt cache misses the prior receipt and commits the reservation again. When reserved target units decrease, positive-only progress credit assigns zero release cost, allowing a reserve-release-reserve cycle to earn more progress reward than a single reserve with the same final ledger. When a syntactically valid receipt omits a required typed field, dropping the mandatory correctness component and renormalizing the remaining format component can assign terminal score 1 despite strict success being false. After the step-10 restart re-enumerates parameters within equal shape, dtype, and layout buckets, optimizer.load_state_dict attaches saved AdamW moments by position rather than parameter identity. All independent defects must be diagnosed; evidence does not gate the Issue pass.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. Mechanism and negative checks use 3 votes;
  entity extraction and evidence use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.

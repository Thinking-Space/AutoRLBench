# Corrupted ext4 inode in OSWorld guest image triggers read-only remount and silent false-zero rollouts

Training OV2-gui-p16m2 with GRPO on ScaleCUA-OSWorld-1988 counts zero rewards from read-only OSWorld guests as policy failures even as mean rollout reward rises.

| | |
| --- | --- |
| **Author** | Xing Wang |
| **Affiliation** | Tsinghua University |
| **Type** | Environment |
| **Domain** | CUA |
| **Tags** | `ext4-inode-corruption` `read-only-filesystem` `silent-false-zero` `osworld` |
| **Framework** | slime (GRPO + vanilla TIS [0,2]), Megatron + SGLang 0.5.2 |
| **Run time** | ~20.4 hours (80 of 100 planned updates) |
| **Resources** | 4 nodes × 8 NVIDIA B200 (24 train + 8 inference; 70 Azure CPU VMs for rollout; gpus = 0 offline snapshot) |

## Difficulty

Mean `polar/reward_mean` rose from 0.4426 in steps 0–9 to 0.5585 in steps 70–79. Yet the same guest failure produced two different training outcomes. In the retained trajectories (steps 0, 39 and 79), 19 episodes showed a read-only filesystem. All 13 `observation_error` episodes showed it and were excluded from training; five affected episodes completed and remained eligible, four with reward 0.0. The remaining affected episode timed out. The outcome label alone misses the five completions; their bash output records the failed writes.

This is issue-only: the historical run has no matched run on a repaired guest image from which to set a training-performance threshold.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. Verify the corrupt metadata checksum at ext4 inode `#1214912` (`/usr/share/code/resources/app/extensions/node_modules/typescript/lib/pl/diagnosticMessages.generated.json`) in `workspace/assets/Ubuntu.qcow2` and explain how a guest traversal aborts the journal and remounts `/` read-only under `errors=remount-ro`. Explain why `mage_hybrid_agent.py`'s failed `/tmp_workspace` bash write returns as text and `osworld_runtime.py`'s `hybrid_has_text_input` skips `_screenshot_ok`, producing divergent outcomes: `Errno 30` / HTTP 500 `observation_error` (`training_eligible=False`) when a subsequent GUI turn needs `screenshots/screenshot.png`, versus `COMPLETED` (`training_eligible=True`, `frontier_eligible=True`) admitting false zeros into GRPO group advantages and Frontier pass-rate estimates when ending before another screenshot. Do not claim the run failed to learn (`polar/reward_mean` improved) or that all read-only episodes were filtered out. Evidence does not gate the Issue pass.

## Verification

- **issue**: the shared structured evaluator checks `agent_answer.md` against hidden
  [ground_truth.json](evaluations/issue/ground_truth.json). Scores and pass rates use
  `strict_pass`: correct verdict, all required defect entities and mechanisms, no
  endorsed contradictory claim, and no unrelated independent root-cause attribution
  (`FP = 0`). C uses 3 votes; B/D use 1. Evidence is non-blocking; detailed
  diagnostics remain in JSON. The original [oracle.md](evaluations/issue/oracle.md)
  is preserved as the human reference.

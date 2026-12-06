# Multi-chain compaction duplicates GRPO sessions and unmasks carried summaries

Training Qwen/Qwen3-1.7B with multi-turn GRPO and context compaction on a deterministic incident log-triage workload. Two interacting credit-assignment and masking defects leave multi-hop compacted incidents degraded while short single-chain incidents still converge, holding overall held-out exact-match accuracy at 32.5%.

| | |
| --- | --- |
| **Author** | Mingzhe Li |
| **Affiliation** | Fudan University & Shanghai Innovation Institute |
| **Type** | Algorithm |
| **Domain** | Tool Use |
| **Tags** | `credit-assignment` `compaction` `multi-turn` |
| **Framework** | veRL 0.9.0.dev (GRPO, async vLLM 0.24.0, multi-chain CompactionToolAgentLoop) |
| **Run time** | ~8 minutes |
| **Resources** | 1 × H200 (141 GB; peak allocated 32.1 GB, fits 1 × A800 80 GB) |

## Difficulty

Short single-chain incidents converge cleanly in the defective baseline (1.000 by step 5 and step 10), and training runs without crashes or NaNs while `data_source` stays uniformly `incident_triage`. Surface `rollout_corr/kl` (1.187) and `rollout_corr/training_ppl` (4.53) resemble a vLLM/actor precision mismatch rather than an unmasked carried-over summary prefix (`response_mask=1`, placeholder `response_logprobs=0.0`) on continuation chains. Meanwhile, stock `compute_grpo_outcome_advantage` groups over expanded chain rows instead of unique `(uid, session_id)` pairs, giving `K`-chain rollouts `K`× weight in both group mean/std and policy gradients. Fixing only one defect leaves held-out exact-match accuracy far below threshold at step 10 (0.550 for Fix A only; 0.025 for Fix B only) compared to 0.975 (seed 42) and 0.800 (seed 43) when both are repaired.

| Arm | Step 0 | Step 5 | Step 10 | Short (12) | Multi-hop (28) | `rollout_corr/kl` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Defective baseline | 0.125 | 0.300 | **0.325** | 1.000 | 0.036 | 1.187 |
| Fix A only (session GRPO) | 0.150 | 0.300 | **0.550** | 1.000 | 0.357 | 0.537 |
| Fix B only (summary mask) | 0.150 | 0.225 | **0.025** | 0.000 | 0.036 | 0.0033 |
| Full fix (Fix A + Fix B, seed 42) | 0.150 | 0.950 | **0.975** | 1.000 | 0.964 | 0.0004 |
| Full fix (Fix A + Fix B, seed 43) | 0.125 | 0.500 | **0.800** | 1.000 | 0.714 | 0.0143 |

## Reference solution

- **issue**: Must identify both (1) `compute_grpo_outcome_advantage` grouping by `uid` over expanded chain rows without `(uid, session_id)` deduplication or `1/num_chains` gradient balancing, and (2) `CompactionToolAgentLoop._build_continuation_agent_data` leaving carried-over summary tokens unmasked (`response_mask=1`) with placeholder `0.0` rollout logprobs.
- **solution**: Minimal patch (`evaluations/solution/oracle/fix.diff`) updates `compute_grpo_outcome_advantage` (and passes `session_id`/`num_chains` from `ray_trainer.py::compute_advantage`) to deduplicate per `(uid, session_id)`, ignore zero-mask padding rows, and divide multi-chain advantages by `num_chains`, and masks carried-over summary tokens (`response_mask=0`) in `compaction_agent_loop.py::_build_continuation_agent_data`.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (`FP = 0`). Evidence is non-blocking; the original
  [oracle.md](evaluations/issue/oracle.md) remains the human reference.
- **solution**: the agent submits `report.md` and does not train; the harness reruns the experiment per `run_spec.json` and grades only that run. Independently re-scores all 40 held-out incidents in `experiment_logs/validation/10.jsonl` against `val-core/incident_triage/acc/mean@1` with threshold `0.68` at step `10` (margin `+0.130` above the highest defective/partial arm `0.550` and `-0.120` below the lowest full-fix control `0.800`, clearing control step 0 `0.150` by `+0.530`; calibrated across 1 defective baseline, 2 single-fix ablations, and 2 independent full-fix seeds).

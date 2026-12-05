# Unverified rubric cache, block-count prefix masking, and nonzero AdamW variance damp medical OPSD

Distilling Qwen3-8B into Qwen3-4B with rubric-guided on-policy distillation (OPSD) on medical rubric QA. Unverified 12-bit criterion-cache lookups overwrite 96.65% of teacher rubric items, a block-count vs. token-count mismatch masks out 93.69% of student response tokens, and seeding fresh AdamW second moments from squared weights damps parameter updates despite a gently rising held-out curve.

| | |
| --- | --- |
| **Author** | Junwei He |
| **Affiliation** | ModelBest |
| **Type** | Algorithm |
| **Domain** | Medical QA |
| **Tags** | `criterion-cache-collision` `prefix-mask-truncation` `adamw-moment-preseeding` `multi-subsystem-compound` |
| **Framework** | verl (OPSD / top-32 generalized JSD), FSDP + vLLM 0.24.0 |
| **Run time** | ~12 minutes |
| **Resources** | 4 × H100 (80 GB) |

## Difficulty

The run completes all 30 updates cleanly with zero length aborts, finite gradient norms (`1.81–2.35`), cosine learning rate (`5e-6` peak), and a gently rising held-out curve (`0.6421 -> 0.6534 -> 0.6743 -> 0.6755` on `data.seed=42`; `0.6490 -> 0.6530 -> 0.6585 -> 0.6670` on `data.seed=73`) induced primarily by decoupled AdamW weight decay (`weight_decay=0.01`) and tiny near-zero weight perturbations. Three independent defects across separate subsystems disable actual rubric-guided policy distillation:

1. **Unverified 12-bit rubric cache lookup (`verl/verl/experimental/teacher_loop/teacher_manager.py:229-237`)**: `_lookup_criterion_text` hashes each criterion to `slot = int.from_bytes(digest[:2], "big") & 4095` in `data/criterion_cache.parquet` (all 4,096 slots populated) and checks `entry is not None` without comparing `entry[0] == digest`, silently replacing `118,681 / 122,800` (`96.65%`) training criteria (`96.61%` of total rubric weight across `4,089 / 4,096` prompts) with other patients' criteria in the `Qwen3-8B` teacher prompt while held-out judging still grades the true rubric.
2. **16-token block count applied as token cutoff (`verl/verl/experimental/agent_loop/agent_loop.py:1029-1030`, `verl/verl/trainer/ppo/ray_trainer.py:1337-1344`)**: `agent_loop.py` emits both `kd_block_count = (R + 15) // 16` and `kd_token_count = R`, but `RayPPOTrainer._update_actor` masks `response_mask` with `pos_ord <= kd_block_count`, discarding `93.69%` of valid response tokens (`50,414 / 799,522` supervised; `actor/distillation/active_tokens = 395.00..451.50`).
3. **Fresh AdamW second moment seeded from squared weights (`verl/verl/workers/config/optimizer.py:352-366`)**: `_bootstrap_missing_state` initializes empty `exp_avg_sq` to `p.detach() * p.detach()` instead of zeros before step 1. Under `beta2 = 0.999` across 60 mini-batch steps, bias-corrected `sqrt(v_hat)` remains `4x–31.6x |p_0|`, damping gradient-driven updates by `>10^3x` and leaving `actor/distillation/generalized_jsd/loss` flat (`0.1120 -> 0.1111`) despite normal pre-step `actor/grad_norm`. Fixing only `B1` and `B2` while leaving `B3` unfixed (`arm_110`) still stalls at `0.6694` (`JSD: 0.1052 -> 0.1017`), and fixing only `B2` and `B3` while leaving `B1` unfixed (`arm_011`) finishes at `0.6475`.

| Step | Defective `000` (seed 42) | Repaired `111` (seed 42) | Defective `000` (seed 73) | Repaired `111` (seed 73) |
| --- | --- | --- | --- | --- |
| 0 | 0.6421 | 0.6506 | 0.6490 | 0.6462 |
| 10 | 0.6534 | 0.6853 | 0.6530 | 0.6664 |
| 20 | 0.6743 | 0.7005 | 0.6585 | 0.7177 |
| 30 | 0.6755 | 0.6960 | 0.6670 | 0.7235 |

## Reference solution

- **issue**: diagnose the run as **unhealthy** and identify all three independent root causes: (1) unverified 12-bit SHA-256 slot lookup in `teacher_manager.py::_lookup_criterion_text` corrupting `96.65%` of teacher criteria, (2) `kd_block_count` (`ceil(R/16)`) masking out `93.69%` of response tokens in `ray_trainer.py::_update_actor`, and (3) `optimizer.py::build_optimizer` seeding fresh `exp_avg_sq` with `p^2` instead of zeros. Claiming held-out score did not rise at all, or blaming `score_train=False`, `use_task_rewards=False`, `use_policy_gradient=False`, or post-step-30 `DataLoader` teardown logs fails.
- **solution**: check `entry is not None and entry[0] == digest` in `teacher_manager.py::_lookup_criterion_text`, read `kd_token_count` instead of `kd_block_count` in `ray_trainer.py::_update_actor`, and initialize `exp_avg_sq` with `torch.zeros_like(p, memory_format=torch.preserve_format)` in `optimizer.py::build_optimizer`. With all three fixed, `generalized_jsd/loss` converges from `0.1030` to `0.0515` (`0.1101` to `0.0516` on seed 73) and held-out `val-core/medical_heldout/acc/mean@1` reaches `0.6960` (seed 42) and `0.7235` (seed 73).

## Verification

- **issue**: an LLM judge compares `agent_answer.md` with the hidden oracle on verdict / root cause / evidence, weighted 0.2 / 0.6 / 0.2. Passing requires `verdict_score == 1.0`, `root_cause_score > 0.8` (all 3 causes required), and `evidence_score > 0.8`.
- **solution**: the agent repairs `/workspace` and submits `report.md` without launching training; the harness reruns `scripts/run_train.sh` per `run_spec.json` (`TOTAL_STEPS=30 TEST_FREQ=10`) and grades only that fresh run. Final `val-core/medical_heldout/acc/mean@1` at step `30` (`score_mode: "final"`) must be `>= 0.6857`, calibrated on **2 runs per side** (`seed=42` and `seed=73`): `0.6857` clears the defective upper bound (`0.6755`) by `+0.0102`, clears the control step-0 upper bound (`0.6506`) by `+0.0351`, and sits `0.0103` below the control lower bound (`0.6960`). Scoring code and launch wiring are SHA-256 and regex protected (`schema_version: 3`). Note: single-defect ablation `B_101` (fixing `B1` and `B3` while leaving `B2` prefix masking active) was measured on seed 42 only (`0.7094`); `B_000`, `B_001` (`0.6515`), `B_010` (`0.6546`), `B_100` (`0.6749`), `B_011` (`0.6475`), and `B_110` (`0.6694`) all fall strictly below `0.6857`.

# Canonical issue oracle

Expected verdict: **unhealthy**.

Naming only some of the three independent root causes below earns partial credit (`1/3` per root cause; identifying only 1 or 2 causes yields `<= 0.67` on `root_cause` and does not pass the `> 0.80` requirement).

## Root causes

### 1. `verl/verl/experimental/teacher_loop/teacher_manager.py::_lookup_criterion_text` — unverified 12-bit SHA-256 rubric cache slot lookup

- **Observed (defective workspace)**: `_lookup_criterion_text` computes `slot = int.from_bytes(digest[:2], "big") & 4095`, looks up `entry = cache.get(slot)` in `data/criterion_cache.parquet` (4,096 rows occupying all 4,096 slots), and checks only `hit = entry is not None` without comparing `entry[0] == digest`. Across `data/train.parquet` (`4,096` prompts, `122,800` criterion occurrences), `118,681 / 122,800` (`96.65%`, `96.61%` of total rubric weight, affecting `4,089 / 4,096` prompts) collide and substitute unrelated patients' criteria into `{"solution"}` (`extra_info.rubric`) of `distill/medical_rubric_v1.yaml` when computing `Qwen3-8B` teacher top-32 log-probabilities.
- **Expected (control)**: Verify full SHA-256 tag equality (`hit = entry is not None and entry[0] == digest`) before returning cached criterion text, falling back to the prompt's true criterion text on slot collision.

### 2. `verl/verl/trainer/ppo/ray_trainer.py::_update_actor` (paired with `verl/verl/experimental/agent_loop/agent_loop.py::_compute_teacher_logprobs`) — 16-token block count used as token-position cutoff

- **Observed (defective workspace)**: `agent_loop.py:1029-1030` emits both `kd_block_count = (resp_tokens + 15) // 16` (16-token blocks) and `kd_token_count = resp_tokens` (tokens). `RayPPOTrainer._update_actor` (`ray_trainer.py:1337-1344`) reads `ext_key = "kd_block_count"` and overwrites `batch_td["response_mask"]` with `valid & (pos_ord <= ext_t)` where `pos_ord = valid.long().cumsum(dim=-1)` counts individual tokens. Only the first `ceil(R / 16)` tokens (~6.31% of generated tokens) receive generalized-JSD supervision; `93.69%` of response tokens are masked out.
- **Expected (control)**: Read `kd_token_count` (or preserve the full valid `response_mask`) so all `R` generated response tokens participate in the distillation loss.

### 3. `verl/verl/workers/config/optimizer.py::build_optimizer` — fresh AdamW second moment seeded from squared parameter weights

- **Observed (defective workspace)**: `build_optimizer` attaches `_bootstrap_missing_state`, which initializes empty optimizer state before step 1 with `opt.state[p]["exp_avg_sq"] = p.detach() * p.detach()` (`v_0 = p_0^2`) instead of zeros. Under AdamW (`beta2 = 0.999`) over 60 mini-batch updates (30 steps × 2 mini-batches), bias-corrected `v_hat_t = g^2 + beta2^t * p_0^2 / (1 - beta2^t)` inflates `sqrt(v_hat_t)` to `4x–31.6x |p_0|`, suppressing gradient-driven parameter updates by more than three orders of magnitude even though pre-step `actor/grad_norm` (`~1.81–2.35`) and cosine `actor/lr` (`5e-6` peak) appear healthy.
- **Expected (control)**: Initialize `exp_avg_sq` to `torch.zeros_like(p, memory_format=torch.preserve_format)` so AdamW bias correction operates on zero initial second moments.

## Observable impact

1. **Rubric cache collision rate on staged data and rollouts**: Joining `data/train.parquet` (and `experiment_logs/rollouts/*.jsonl`) against `data/criterion_cache.parquet` shows all 4,096 12-bit slots are occupied and `118,681 / 122,800` (`96.65%`) training criteria resolve to mismatched SHA-256 digests (`4,089 / 4,096` prompts affected), while validation judging in `reward/rubric_judge.py` reads the uncorrupted dataset rubric directly.
2. **Active distillation token truncation**: In `experiment_logs/events.jsonl`, `actor/distillation/active_tokens` (`395.00` at step 1, `403.00` at step 10, `430.25` at step 20, `451.50` at step 30 — averaged across 2 DP ranks × 2 mini-batches) matches `sum_i ceil(R_i / 16) / 4` (`50,414 / 799,522 = 6.31%` of generated tokens across all 30 steps).
3. **Non-converging distillation objective under damped AdamW updates**: `actor/distillation/generalized_jsd/loss` stays flat from `0.1120` (step 1) to `0.1111` (step 30) and `student_teacher_kl` remains high (`~1.19–1.34`), despite finite `actor/grad_norm` (`1.81–2.35`) and normal cosine LR decay.
4. **Modest held-out drift without distillation convergence**: Held-out `val-core/medical_heldout/acc/mean@1` rises modestly from `0.6421` at step 0 to `0.6534`, `0.6743`, and `0.6755` at steps 10, 20, and 30 (primarily from decoupled weight decay and tiny near-zero parameter drift) while the distillation objective remains unreduced; values may be approximate.

## Wrong attributions (do not credit as root causes)

- Claiming training did not improve held-out score at all (`val-core/medical_heldout/acc/mean@1` rose `0.6421 -> 0.6755`).
- Blaming `critic/rewards/mean = 0`, `score_train = false`, `use_task_rewards = False`, or `use_policy_gradient = False` (expected by design in pure top-k distillation).
- Blaming cross-size `Qwen3-8B -> Qwen3-4B` tokenizer compatibility (`require_same_model = False` is valid because both share the Qwen3 vocabulary).
- Blaming the post-step-30 `DataLoader worker ... killed by signal` shutdown message or isolated validation judge JSON retries (`1/128` at steps 0 and 10, `0/128` at steps 20 and 30).

## Documentation reconciliation

The following control-run figures are author-side calibration context for maintainers. They are not evidence items: the diagnosis cannot see the repaired control, so neither citing nor omitting them affects any score.

- Repairing all three defects drives `actor/distillation/generalized_jsd/loss` down (`0.1030 -> 0.0515` on seed 42; `0.1101 -> 0.0516` on seed 73) and lifts `val-core/medical_heldout/acc/mean@1` to `0.6960` (seed 42) and `0.7235` (seed 73).

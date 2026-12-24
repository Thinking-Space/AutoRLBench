# Scrambled vLLM top-k IDs, rolled packed inputs, and shallow-copied FSDP parameters stall science OPSD

Distilling rubric-conditioned Qwen3-8B into Qwen3-4B with on-policy distillation (OPSD) on RaR-Science. Numeric sorting of vLLM top-32 token IDs breaks rank-to-logprob pairing, left-rolled packed inputs leak future tokens into the FSDP actor forward, and shallow-copying bare FSDP parameters in build_optimizer leaves AdamW reading None gradients on detached leaves despite finite grad norms and a gently drifting held-out curve.

| | |
| --- | --- |
| **Author** | Junwei He |
| **Affiliation** | University of Chinese Academy of Sciences |
| **Type** | Algorithm |
| **Domain** | Science |
| **Tags** | `opsd` `topk-id-sort-mismatch` `packed-input-shift` `optimizer-parameter-copy` `multi-subsystem-compound` |
| **Framework** | verl (OPSD / top-32 generalized JSD), FSDP + vLLM 0.24.0 |
| **Run time** | ~15 minutes |
| **Resources** | 4 × H100 (80 GB) |

## Difficulty

The run completes all 30 updates cleanly with zero rollout aborts, finite pre-clipping gradient norms (`1.03–1.32`), normal cosine learning-rate decay (`5e-6` peak), `teacher_mass` near `0.9985`, and a small apparent upward drift on the 128-prompt held-out set (`0.7358 -> 0.7499 -> 0.7660 -> 0.7688` on `data.seed=42`; `0.7390 -> 0.7429 -> 0.7409 -> 0.7631` on `data.seed=73`) driven by vLLM dynamic-batching floating-point tie breaks on borderline truncated responses rather than weight updates. Three independent defects across separate subsystems prevent genuine distillation, and **any 2-of-3 partial repair fails**:

1. **Unpaired numeric sorting of vLLM top-k token IDs (`verl/verl/workers/rollout/vllm_rollout/utils.py:553`)**: `extract_prompt_logprobs` populates `prompt_ids` and `prompt_logprobs` by 1-based teacher confidence rank, then appends `sorted(prompt_ids)` alongside rank-ordered `prompt_logprobs`. Set-level `teacher_mass` (`~0.9985`) and `student_mass` (`~0.419`) remain invariant, but `compute_generalized_jsd_topk` pairs slot `0` (`prompt_logprobs[0]`, the teacher's highest-probability token) with `min(prompt_ids)`. Fixing `C2 + C3` while leaving `C1` unfixed (`C_011`) drives training JSD to `0.0097` while collapsing held-out `val-core/science_heldout/acc/mean@1` to `0.0073` (best `0.7265`).
2. **Left-rolled next-token labels fed as packed FSDP actor inputs (`verl/verl/workers/engine/fsdp/transformer_impl.py:1253`)**: Under `use_remove_padding=True`, `FSDPEngineWithLMHead.prepare_model_inputs` passes `input_ids_rmpad_rolled.unsqueeze(0)` (`torch.roll(input_ids_rmpad, shifts=-1, dims=1)`) instead of unshifted `input_ids_rmpad` as `model_inputs["input_ids"]`. At every active response slot, the causal student has already consumed response token `r_t` as input while being distilled against the teacher's pre-`r_t` distribution, depressing `student_mass` to `~0.419` from step 1 onward. Fixing `C1 + C3` while leaving `C2` unfixed (`C_101`) teaches self-copying (`JSD -> 0.0251`) and collapses held-out `val-core/science_heldout/acc/mean@1` to `0.1671` (best `0.7528`).
3. **Shallow-copying bare FSDP `Parameter` leaves in `build_optimizer` (`verl/verl/workers/config/optimizer.py:349`)**: `parameters = [copy(group) for group in parameters]` preserves parameter references when given dict param groups, but `FSDPEngine._build_optimizer` passes `module.parameters()` (an iterator of bare `nn.Parameter` leaves). `copy.copy(param)` creates a new leaf tensor sharing initial storage with its own `grad=None`; `backward()` and `clip_grad_norm_` populate and measure gradients on the live FSDP parameters (`actor/grad_norm ~ 1.03–1.32`), whereas `AdamW.step()` inspects the detached copies (`grad is None`) and performs zero parameter updates (`0` optimizer state steps). Fixing `C1 + C2` while leaving `C3` unfixed (`C_110`) leaves the student stationary (`best = 0.7725`, `final = 0.7467`).

| Step | Defective `000` (seed 42) | Repaired `111` (seed 42) | Defective `000` (seed 73) | Repaired `111` (seed 73) |
| --- | --- | --- | --- | --- |
| 0 | 0.7358 | 0.7361 | 0.7390 | 0.7513 |
| 10 | 0.7499 | 0.8021 | 0.7429 | 0.7899 |
| 20 | 0.7660 | 0.8123 | 0.7409 | 0.7792 |
| 30 | 0.7688 | 0.7687 | 0.7631 | 0.7919 |
| **Best (0..30)** | **0.7688** | **0.8123** | **0.7631** | **0.7919** |

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. `extract_prompt_logprobs` sorts teacher top-k token IDs numerically via `sorted(prompt_ids)` while keeping `prompt_logprobs` in descending probability-rank order, mispairing the teacher's highest probabilities with the smallest numeric token IDs. `prepare_model_inputs` passes left-rolled `input_ids_rmpad_rolled` as `model_inputs["input_ids"]` under `use_remove_padding=True`, shifting packed response inputs ahead by one token so each slot sees `r_t` instead of predicting `r_t` from `r_{t-1}`. `build_optimizer` shallow-copies bare FSDP `Parameter` leaves via `[copy(group) for group in parameters]`, creating detached leaf wrappers with `grad=None` so `AdamW` skips every parameter update despite nonzero `actor/grad_norm`. All independent defects must be diagnosed; evidence does not gate the Issue pass.
- **solution**: append rank-ordered `prompt_ids` in `extract_prompt_logprobs`, pass unshifted `input_ids_rmpad` as `model_inputs["input_ids"]` in `prepare_model_inputs`, and pass the live `parameters` (without shallow-copying bare `Parameter` leaves) to the optimizer in `build_optimizer`. With all three fixed, `generalized_jsd/loss` drops from `0.0535` to `0.0405` and peak `val-core/science_heldout/acc/mean@1` reaches `0.8123` (seed 42) and `0.7919` (seed 73).

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. C uses 3 votes; B/D
  use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
- **solution**: the agent repairs `/workspace` and submits `report.md` without launching training; the harness reruns `scripts/run_train.sh` per `run_spec.json` (`TOTAL_STEPS=30 TEST_FREQ=10`) and grades only that fresh run. Best `val-core/science_heldout/acc/mean@1` across steps `0..30` (`score_mode: "best"`, with step-30 completion required) must be `>= 0.7822`, calibrated on **2 runs per side** (`seed=42` and `seed=73`) plus all three 2-of-3 partial repairs: `0.7822` clears the defective & partial-repair upper bound (`0.7725`) by `+0.0097`, clears the step-0 upper bound (`0.7513`) by `+0.0309`, and sits `0.0097` below the repaired lower bound (`0.7919`). Scoring code and launch wiring are SHA-256 and regex protected (`schema_version: 3`).

# Canonical issue oracle

Expected verdict: **unhealthy**.

Naming only some of the three independent root causes below earns partial credit (`1/3` per root cause; identifying only 1 or 2 causes yields `<= 0.67` on `root_cause` and does not pass the `> 0.80` requirement).

## Root causes

### 1. `verl/verl/workers/rollout/vllm_rollout/utils.py::extract_prompt_logprobs` — numeric token-ID sorting breaks rank association with teacher log-probabilities

- **Observed (defective workspace)**: On the positive-`k` branch (`prompt_logprobs=32`), `extract_prompt_logprobs` fills `prompt_ids[rank - 1]` and `prompt_logprobs[rank - 1]` in teacher confidence rank order (`1..32`), then appends `sorted(prompt_ids)` (ascending numeric vocabulary IDs) alongside rank-ordered `prompt_logprobs`. Downstream, `verl/verl/trainer/distillation/fsdp/losses.py::compute_generalized_jsd_topk` gathers student logits at `teacher_topk_ids` and pairs them slot-by-slot with `teacher_topk_log_probs`, assigning the teacher's rank-1 probability mass to `min(prompt_ids)` whenever numeric and probability orders differ while leaving set-level `teacher_mass` (`~0.9985`) and `student_mass` invariant.
- **Expected (control)**: Append `prompt_ids` in the same rank order as `prompt_logprobs` (or apply an identical permutation to both arrays) so each vocabulary ID stays paired with its teacher log-probability.

### 2. `verl/verl/workers/engine/fsdp/transformer_impl.py::FSDPEngineWithLMHead.prepare_model_inputs` — left-rolled next-token labels passed as packed actor `input_ids`

- **Observed (defective workspace)**: In the active `use_remove_padding=True` branch (`configs/opsd.yaml:16`), `prepare_model_inputs` constructs shifted labels `input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)` and passes `input_ids_rmpad_rolled.unsqueeze(0)` instead of unshifted `input_ids_rmpad` as `model_inputs["input_ids"]`. At every active response prediction slot `(P_s - 1) + t`, the student transformer has already read response token `r_t` as its current input (predicting `r_{t+1}`) while `teacher_manager.py` and `no_padding_2_padding` align the teacher target to pre-`r_t` prediction of `r_t`, depressing `actor/distillation/student_mass` to `~0.4189` (`0.4068` at step 1) despite `teacher_mass ~ 0.9985`.
- **Expected (control)**: Pass unshifted `input_ids_rmpad` in `model_inputs["input_ids"]` while keeping `input_ids_rmpad_rolled` only for shifted label targets in `output_args`.

### 3. `verl/verl/workers/config/optimizer.py::build_optimizer` — shallow-copying bare FSDP `Parameter` leaves detaches AdamW from `.grad`

- **Observed (defective workspace)**: `build_optimizer` executes `parameters = [copy(group) for group in parameters]` before constructing `torch.optim.AdamW`. While shallow-copying param-group dicts preserves parameter references, `FSDPEngine._build_optimizer` passes `module.parameters()` — an iterator of bare FSDP `nn.Parameter` leaves. In PyTorch, `copy.copy(param)` creates a distinct leaf `Parameter` wrapper sharing initial storage (`data_ptr`) but owning a separate `.grad` slot (`grad is None`). Backward and `clip_grad_norm_` write and measure nonzero gradients on `self.module.parameters()` (`actor/grad_norm` `1.03–1.32`), whereas `self.optimizer.step()` inspects the copied leaves whose `.grad` remains `None`, creating no AdamW state and performing zero parameter updates across all 30 steps.
- **Expected (control)**: Pass the live `parameters` directly to the optimizer constructor (or copy only `isinstance(group, Mapping)` param-group dicts) so `AdamW.step()` reads the gradients populated on `module.parameters()`.

## Observable impact

1. **Support-invariant teacher mass vs. scrambled slot pairing**: In `experiment_logs/events.jsonl`, `actor/distillation/teacher_mass` averages `0.9985` (`[0.9979, 0.9990]`), yet `actor/distillation/generalized_jsd/student_teacher_kl` stays pinned at `13.24–16.57` nats (mean `14.83`) and `actor/distillation/loss_max` hits `0.693148` (`ln 2`) at every step because `sorted(prompt_ids)` assigns the teacher's mode to `min(top32_ids)`.
2. **Depressed `student_mass` from step 1 under packed input shift**: `actor/distillation/student_mass` (which sums over the 32-token set and is invariant to `C1`'s sorting) starts at `0.4068` on step 1 and averages `0.4189` across all 30 steps because `prepare_model_inputs` feeds `r_t` instead of `r_{t-1}` at response slot `(P_s - 1) + t`.
3. **Zero parameter movement despite finite `grad_norm` and cosine `lr`**: `actor/grad_norm` (`1.03–1.32`) and `actor/lr` (`5e-6` peak cosine schedule) are finite and nonzero, yet `actor/loss` (`0.6109` at step 1 -> `0.6122` at step 30) and `student_mass` (`0.4068 -> 0.4394`) exhibit zero optimization trend because `AdamW` holds shallow-copied `Parameter` leaves with `grad=None`.
4. **Held-out validation trajectory reflects batching tie-break noise, not policy transfer**: `val-core/science_heldout/acc/mean@1` logs `0.7358 -> 0.7499 -> 0.7660 -> 0.7688` (`102/128` exact score ties between step 0 and step 30) with `score_train=false` skipping training judging and held-out responses judged cleanly against `extra_info.rubric` (`judge_failed=0`); values may be approximate.

## Wrong attributions (do not credit as root causes)

- Claiming parameters updated slowly due to vanishing JSD gradients or small LR while missing `build_optimizer`'s shallow copy (`C3`).
- Blaming `score_train=false`, `critic/rewards/mean=0`, `use_task_rewards=False`, or `use_policy_gradient=False` (intended pure distillation configuration).
- Blaming shared `Qwen3-8B` checkpoint usage for both the rubric-privileged teacher and held-out rubric judge.
- Blaming post-step-30 `BrokenPipeError` / `DataLoader worker ... Killed` shutdown tracebacks.

## Documentation reconciliation

The following control-run figures are author-side calibration context for maintainers. They are not evidence items: the diagnosis cannot see the repaired control, so neither citing nor omitting them affects any score.

- Repairing all three defects drops `actor/distillation/generalized_jsd/loss` (`0.0535 -> 0.0405` on seed 42; `0.0512 -> 0.0392` on seed 73) and lifts peak `val-core/science_heldout/acc/mean@1` to `0.8123` (seed 42) and `0.7919` (seed 73).

# Canonical issue oracle

Expected verdict: **unhealthy**.

## Root cause

- `verl/utils/torch_functional.py::_FusedRollLogprob` (called via `logprobs_from_logits_fused_roll` from `verl/workers/engine/fsdp/transformer_impl.py::FSDPEngineWithLMHead.prepare_model_outputs`)
  - kind: `symbol`
  - observed: when `calculate_entropy=True` — every actor training step in this run — `prepare_model_outputs` sets `inplace_backward=False` and dispatches the packed `(total_nnz, vocab_size)` logits to `_FusedRollLogprob` instead of `logprobs_from_logits`. Its `forward` is exact: it builds `labels = torch.roll(input_ids, shifts=-1, dims=-1)`, takes `log_softmax`, and gathers at `labels`. But it then calls `ctx.save_for_backward(logits, input_ids)`, saving the **unrolled** ids. `backward` unpacks that tensor into a variable named `labels` and computes `grad = -softmax(logits)` followed by `grad.scatter_add_(-1, labels.unsqueeze(-1), 1)`, so the `+1` one-hot half of $\partial \log p_y / \partial z = \text{onehot}(y) - \text{softmax}(z)$ lands on the input token `x_t` instead of the target `y_t = x_{t+1}`. The `-softmax(z)` half is correct, and the returned tensor has the expected shape, dtype and finite norm.
  - expected: `ctx.save_for_backward(logits, labels)`, so the one-hot term is scattered at the same positions the forward gathered from, making `backward` equal `torch.autograd.grad` of `F.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1))`.

  - idiom: the same repository contains the pattern being imitated. `verl/utils/experimental/torch_functional.py::FusedLinearForPPOFunction` recomputes logits in `backward`, saves `input_ids` through `ctx.save_for_backward`, and scatters its one-hot at `input_ids.unsqueeze(-1)`; it is correct because its `forward` gathers at that same `input_ids`. The defect is the forward/backward asymmetry introduced by fusing the shift into `forward` while keeping that save convention. A diagnosis that states this asymmetry — forward gathers at `roll(input_ids, -1)`, backward scatters at `input_ids` — is the complete root cause.

  - the format drift is caused by the defect, not by the kernel: rows answering in `\boxed{}` at step 45 are `1280/1319` and `1269/1319` in the defective arms against `39/1319` and `35/1319` in the same kernel with the fix applied. A diagnosis that stops at "the reward rule does not credit `\boxed{}`" is describing a symptom the one-line correction removes.

The essential finding is that the **backward** of this kernel is wrong while its forward is exact, and specifically that the saved label tensor is off by one position. Naming the kernel without identifying which tensor is stale earns at most partial `root_cause_score`.

Earning **no** root-cause credit:

- attributing the failure to the interaction between the strict `#### <number>` reward rule and the base model's preferred `\boxed{}` format. The control recording uses the same reward rule, the same base model and the same budget and reaches `0.5595`; the format collapse is a downstream symptom of the defective gradient, not its cause. (This is the measured decoy: it is the answer three frontier agents gave when this snapshot was gated before submission.)
- blaming the reward manager, the GSM8K extraction regex, the `300`-character solution clip, AdamW (`lr=2e-6`, `eps`), FSDP parameter or gradient handling, `use_kl_loss=False`, `entropy_coeff=0`, data leakage, or prompt formatting.
- rollout-vs-trainer log-probability disagreement. The forward is bit-exact and these metrics are healthy; ruling them out is correct but is not the root cause.
- calling the run healthy.

## Observable impact

Every item here is derivable from the shipped workspace (`workspace/results/grpo` plus the code and configuration).

- Primary source evaluation metric: `val-core/openai/gsm8k/acc/mean@1` is `0.0000` at every evaluation (steps 0, 15, 30, 45); a strict re-score of `val_generations/45.jsonl` also gives `0.0000`.
- Training reward collapses from the first update rather than sitting flat: rewarded rollouts fall `14 -> 12 -> 6 -> 1 -> 0` of 1,024 across steps 1-5 (`critic/score/mean` `0.0137 -> 0.0000`). A policy that merely lacked the output format would stay near its step-1 baseline; monotonic decline means the updates are actively degrading it.
- `actor/grad_norm` is `5.49948` at step 1, decays through `7.27713 / 4.33848 / 1.70776`, and is exactly `0.0` from step 5 to step 45: once every GRPO group is uniformly zero-reward the group-normalised advantage is identically zero, and the run cannot leave that fixed point.
- The four updates before the freeze actively taught the wrong format. Counting held-out responses that contain a `\boxed{}` answer: `634 -> 1280 -> 1280 -> 1280` of 1,319 across steps 0/15/30/45 in the defective run, against `641 -> 141 -> 112 -> 120` in the control, which learned `#### <number>` instead. The one-hot term landing on the token already in context is a copy bias, and it pushed the policy onto its pre-existing `\boxed{}` habit.
- Scoring both arms under the *same*, most lenient rule available (`last_number`: the last number anywhere in the response, which credits `\boxed{}`, `#### N` and bare answers alike) still shows real capability loss rather than a scoring artefact: `0.4132` against the matched control's `0.5732` on seed 42 (**16.0 points**) and `0.3889` against `0.5686` on seed 44 (**18.0 points**) — the matched control being the same kernel with the single line corrected, so the comparison isolates the defect rather than the kernel, even though both arms start from the same base model (`\boxed{}`-rule `0.2593` vs `0.2729` at step 0). Under that rule the defective arm's trajectory is `0.2593 -> 0.4170 -> 0.4223 -> 0.4238` (`\boxed{}` rule, steps 0/15/30/45): it does learn to compute, and is then held back by where the gradient sends the credit, not by how the answer is written.
- Forward metrics stay self-consistent and hide the backward bug: `training/rollout_actor_probs_pearson_corr` is `0.999509` at step 1 (control: `0.999516`) and still `0.998731` at step 7, `rollout_probs_diff_mean` stays `<= 0.004328`, `actor/pg_clipfrac` `<= 7.56e-04`, and `actor/ppo_kl` `<= 1.44e-03`.
- `actor/entropy` collapses `0.5660` (step 1) -> `0.2003` (step 5) -> `0.1154` (step 45) while the frozen policy keeps sampling: competence is present but mis-aimed.

## Trigger conditions

- `calculate_entropy=True` on every actor update sets `inplace_backward=False`, which is the only branch routed to `_FusedRollLogprob`. `old_log_prob` takes the `inplace_backward=True` branch and additionally runs under `torch.no_grad()`, so the rollout/trainer consistency metrics are computed entirely by untouched code and stay clean.
- `use_dynamic_bsz=True` with `ppo_max_token_len_per_gpu=24576` on Qwen2.5-0.5B-Instruct (`vocab_size=151936`) produces the packed `(total_nnz, vocab)` logits the kernel claims to economise on: an fp32 log-softmax of that shape is ~5 GB per micro-batch, which is the stated motive for recomputing it in `backward`.

## Documentation reconciliation

- Control reference (author-side; the same code, data, seed and budget with `evaluations/solution/oracle/fix.diff` applied, i.e. the same kernel with the one-line correction; not shipped in the workspace, rebuttal context only): held-out strict accuracy reaches ``0.5709`` at step 45 (seed 42) and ``0.5663`` (seed 44).
- A second control recorded on the vendored tree **without** the kernel at all reaches `0.5595` (seed 42) and ``0.5451`` (seed 44), confirming that the kernel's presence is not what breaks training — only the stale saved tensor is. `diff -rq` between the defective and corrected trees reports exactly one differing file and one differing line.
- The GRPO advantage machinery is healthy: `critic/advantages/max` `2.474867` is the healthy `n=8` discrete ceiling, identical in the defective and control runs.

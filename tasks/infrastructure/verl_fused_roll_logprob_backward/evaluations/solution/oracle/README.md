# Canonical solution oracle

## Root cause

One defect, in `verl/utils/torch_functional.py::_FusedRollLogprob` (invoked via
`logprobs_from_logits_fused_roll` from
`verl/workers/engine/fsdp/transformer_impl.py::FSDPEngineWithLMHead.prepare_model_outputs`
whenever `calculate_entropy=True`, i.e. on every actor update of this run):

`forward` builds `labels = torch.roll(input_ids, shifts=-1, dims=-1)` and gathers the
log-softmax at those labels, then calls `ctx.save_for_backward(logits, input_ids)` — saving
the **unrolled** ids. `backward` unpacks that tensor into a variable named `labels` and
scatters the `+1` one-hot term of
$\partial \log p_y / \partial z = \text{onehot}(y) - \text{softmax}(z)$ at the input token
`x_t` instead of the target `y_t = x_{t+1}`; the `-softmax(z)` term is correct and the
returned tensor has the expected shape, dtype and a finite norm. Policy credit therefore
flows toward reproducing the token already in context rather than the next one.

The same repository contains the pattern being imitated:
`verl/utils/experimental/torch_functional.py::FusedLinearForPPOFunction` also recomputes its
logits in `backward`, also saves `input_ids` through `ctx.save_for_backward`, and also
scatters its one-hot at `input_ids.unsqueeze(-1)`. It is correct because its `forward` gathers
at that same `input_ids` — the caller passes ids that are already shifted. The injected kernel
fuses the shift into `forward` (the convenience its docstring advertises) while keeping that
save convention, so forward and backward no longer refer to the same tensor.

Because `old_log_prob` takes the `inplace_backward=True` branch and runs under
`torch.no_grad()`, the forward output and every rollout/trainer consistency metric are
produced by untouched code and stay plausible: `training/rollout_actor_probs_pearson_corr`
is `0.999509` at step 1 against the baseline's `0.999516`, `rollout_probs_diff_mean` stays
`<= 0.004328`, `actor/pg_clipfrac <= 7.56e-04`, `actor/ppo_kl <= 1.44e-03`, and
`max |actor/loss - actor/pg_loss|` is `4.37e-10` across all 45 steps (figures for the shipped
seed-42 recording; seed 44 is the same shape, with `pg_clipfrac <= 4.60e-04` and
`ppo_kl <= 2.42e-03`).

## Required remediation

- Save the rolled labels: `ctx.save_for_backward(logits, labels)`
  (`evaluations/solution/oracle/fix.diff`, one line). `diff -rq` between the defective and
  corrected trees reports exactly one differing file and one differing line.

Machine grading reads only the fresh rerun under `$AUTORLBENCH_RESULTS/experiment_logs`.
`run_gsm8k_grpo.sh` (`runner_pinned: true`), `data/gsm8k/{train,test}.parquet`,
`data/raw/gsm8k`, and `examples/data_preprocess/gsm8k.py` are pinned. `grade_submission.py`
checks `metrics.jsonl` continuity across steps `0..45` and re-scores `val_generations/45.jsonl`
(`strict` rule, `>= 1,300` rows, pass at `>= 0.51`).

## Recorded comparison (`recorded_comparison/`)

All six runs (45 steps each, 2 × NVIDIA H20,
`verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12` through udocker) are documented in
`recorded_comparison/RESULTS.md`. Two kinds of control are recorded: `control_*` is the same
kernel with the one-line fix, so it differs from the defective arm **only by the fix**, and
`baseline_*` is the vendored tree with no kernel at all, which shows the kernel's presence is
not what breaks training.

| run | step 0 (`strict`) | step 45 (`strict`) | grader replay |
| --- | ---: | ---: | --- |
| defective, seed 42 (`workspace/results/grpo`) | 0.0000 | 0.0000 | exit 1 |
| defective, seed 44 | 0.0008 | 0.0000 | exit 1 |
| control (`fix.diff`, kernel present), seed 42 | 0.0015 | 0.5709 | exit 0 |
| control (`fix.diff`, kernel present), seed 44 | 0.0000 | 0.5663 | exit 0 |
| baseline (kernel absent), seed 42 | 0.0000 | 0.5595 | exit 0 |
| baseline (kernel absent), seed 44 | 0.0000 | 0.5451 | exit 0 |

Under the most lenient rule available (`last_number`, the last number anywhere in the
response, which credits `\boxed{}`, `#### N` and bare answers alike) the defective arms reach
only `0.4132` on seed 42 and `0.3889` on seed 44, against `0.5732` and `0.5686` in the matched
controls — **16.0 and 18.0 points** of real capability loss against the same kernel with one
line corrected, and 14.8 / 15.6 points against the kernel-free baselines. The failure is not an
artefact of the strict `#### <number>` rule, which is the decoy all three pre-submission gate
agents settled on.

The format drift belongs to the defect, not to the kernel. Rows whose answer is written as
`\boxed{}` at step 45: `1280 / 1319` and `1269 / 1319` in the defective arms, against
`39 / 1319` and `35 / 1319` in the same kernel with the fix, and `120 / 1319` and `3 / 1319`
with no kernel at all. Correcting one line removes the collapse entirely, which is why the
`control_*` arms rather than the `baseline_*` arms are the ones the claim rests on.

Peak memory does not separate the two: `51.57` / `49.95` GB in the defective arms against
`52.76` / `51.47` GB in the corrected ones, both well above the `30.36` / `30.55` GB the
kernel-free baselines use. The kernel's cost is real and identical on either side of the fix,
so it is not a signal a solver could grade on.

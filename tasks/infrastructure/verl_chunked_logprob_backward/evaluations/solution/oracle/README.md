# Canonical solution oracle

## Root cause

Both defects reside in `verl/utils/torch_functional.py::_ChunkedLogProbFromLogits.backward`
(invoked via `logprobs_from_logits_with_chunking` from
`verl/workers/engine/fsdp/transformer_impl.py::FSDPEngineWithLMHead.prepare_model_outputs`
whenever `logits_rmpad.numel() * 4 > _LOGPROB_CHUNK_BYTES_THRESHOLD`):

1. **Reversed chunk pairing**: `logit_chunks` and `label_chunks` are walked in reverse while
   `grad_out` is sliced forward using an independent `offset`, and `grad_chunks[::-1]` restores
   the output shape. Chunk `k` receives the upstream advantages of chunk `K - 1 - k`.
2. **Missing one-hot target term**: the gradient computes `(-grad_out * p)` with
   `p = torch.softmax(lg.float(), dim=-1)`, omitting the `-onehot(labels)` subtraction in
   $\partial \log p_y / \partial z = \text{onehot}(y) - \text{softmax}(z)$.

Because `old_log_prob` runs under `torch.no_grad()`, forward outputs and forward metrics
(`actor/loss == actor/pg_loss` residual `<= 9.31e-10`, `training/rollout_actor_probs_pearson_corr = 0.99952`
at step 1, `actor/pg_clipfrac <= 0.00386`) remain plausible while policy gradient credit assignment
is orthogonal to the true gradient.

## Required remediation

- Walk chunks in forward order (`for s in range(0, logits.shape[0], cs): e = min(s + cs, logits.shape[0])`)
  and index `grad_out[s:e]` directly, and subtract the target one-hot indicator via
  `p.scatter_add_(-1, labels[s:e, None], -torch.ones_like(p[:, :1]))` before multiplying by
  `-grad_out[s:e].unsqueeze(-1)` (`evaluations/solution/oracle/fix.diff`).

Machine grading reads only the fresh rerun under `$AUTORLBENCH_RESULTS/experiment_logs`.
`run_gsm8k_grpo_chunked.sh` (`runner_pinned: true`), `data/gsm8k/{train,test}.parquet`,
`data/raw/gsm8k`, and `examples/data_preprocess/gsm8k.py` are pinned. `grade_submission.py`
checks `metrics.jsonl` continuity across steps `0..50` and re-scores `val_generations/50.jsonl`
(`strict` rule, `>= 1,300` rows, pass at `>= 0.51`).

## Recorded comparison (`recorded_comparison/`)

All six runs (50 steps each, 1 × A100-SXM4-80GB, `verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12`
through udocker) are documented in `recorded_comparison/RESULTS.md`. Both single-fix ablations
stay at `0.0000` at step 50, confirming both fixes are required:

| run | step 0 (`strict`) | step 50 (`strict`) | grader replay |
| --- | ---: | ---: | --- |
| defective, seed 42 (`workspace/results/run1`) | 0.0015 | 0.0000 | exit 1 |
| defective, seed 44 | 0.0015 | 0.0000 | exit 1 |
| fix chunk pairing only (ablation A), seed 42 | 0.0000 | 0.0000 | exit 1 |
| fix one-hot only (ablation B), seed 42 | 0.0008 | 0.0000 | exit 1 |
| control (`fix.diff`), seed 42 | 0.0008 | 0.5663 | exit 0 |
| control (`fix.diff`), seed 44 | 0.0000 | 0.5603 | exit 0 |

# Chunked log-probability backward reverses chunk pairing and omits target one-hot term

Training Qwen2.5-0.5B-Instruct with GRPO on GSM8K, `FSDPEngineWithLMHead` routes large packed logits tensors through `_ChunkedLogProbFromLogits` in `verl/utils/torch_functional.py`. Its forward pass computes exact fp32 chunked log-softmax probabilities, while its backward pass contains two compounding bugs: it walks logits chunks in reverse while consuming `grad_out` forward with an independent offset (misattributing upstream advantages across chunks), and it omits the target `+1` one-hot gradient term in $\partial \log p_y / \partial z = \text{onehot}(y) - \text{softmax}(z)$. Because `old_log_prob` runs under `torch.no_grad()`, forward diagnostics (`actor/loss == actor/pg_loss`, `actor/pg_clipfrac`, `training/rollout_actor_probs_pearson_corr`) remain plausible while step-50 GSM8K accuracy collapses to `0.0000` (seeds 42 and 44) and both single-fix ablations stay at `0.0000` against `0.5663` / `0.5603` in the control.

| | |
| --- | --- |
| **Author** | Maoqi Liu |
| **Affiliation** | Beijing University of Posts and Telecommunications |
| **Type** | Infrastructure |
| **Domain** | Math |
| **Tags** | `verl` `grpo` `gsm8k` `autograd` `custom-backward` `chunked-logprob` `gradient-direction` |
| **Framework** | verl 0.9.0.dev (GRPO), FSDP + vLLM 0.17.0 colocated, `run_gsm8k_grpo_chunked.sh` (50 steps, `test_freq=10`) |
| **Run time** | ~50 minutes per run (1 defective + 1 control + ablations) |
| **Resources** | 1 × A800/A100 (80 GB) |

## Difficulty

Both bugs live inside `_ChunkedLogProbFromLogits.backward` in `verl/utils/torch_functional.py`, alongside the existing `entropy_from_logits_with_chunking` helper and wired into `verl/workers/engine/fsdp/transformer_impl.py` when `logits_rmpad.numel() * 4 > _LOGPROB_CHUNK_BYTES_THRESHOLD` (1 GiB):

```python
    @staticmethod
    def backward(ctx, grad_out):
        logits, labels = ctx.saved_tensors
        cs = ctx.chunk_size
        logit_chunks = list(logits.split(cs))
        label_chunks = list(labels.split(cs))
        grad_chunks, offset = [], 0
        # Walk chunks in reverse so the (chunk, V) softmax buffer of the tail
        # chunk is freed before the next chunk is materialised.
        for lg, lb in zip(reversed(logit_chunks), reversed(label_chunks)):
            n = lg.shape[0]
            p = torch.softmax(lg.float(), dim=-1)
            grad_chunks.append((-grad_out[offset : offset + n].unsqueeze(-1) * p).to(logits.dtype))
            offset += n
        return torch.cat(grad_chunks[::-1]), None, None
```

1. **Reversed chunk pairing**: `logit_chunks` is iterated in reverse while `grad_out` is sliced forward with `offset`, so chunk `k` receives chunk `K - 1 - k`'s upstream gradients (prompt tokens and different prompts receive each other's advantages). `grad_chunks[::-1]` restores the output shape, dtype, and total scalar norm, hiding the permutation.
2. **Missing one-hot target term**: the exact derivative is $\partial \log p_y / \partial z = \text{onehot}(y) - \text{softmax}(z)$, so `-grad_out * (p - onehot)` is required; omitting `scatter_add_(-1, labels[s:e, None], -1)` reduces the update to `-grad_out * softmax(z)`, suppressing competition without reinforcing target tokens.

Because `old_log_prob` runs inside `torch.no_grad()`, the forward pass of `_ChunkedLogProbFromLogits` is exact and all forward decoys stay indistinguishable early in training: at step 1 of `defective_seed42`, `actor/loss` equals `actor/pg_loss` (`max |actor/loss - actor/pg_loss| <= 9.31e-10` across all 50 steps), `actor/ppo_kl = 0.00012`, `actor/pg_clipfrac = 0.00008`, `training/rollout_actor_probs_pearson_corr = 0.99952`, and `critic/advantages/max = 2.474867`. Only `actor/entropy` and `critic/score/mean` reveal that updates fail to reinforce valid GSM8K completions.

| run | step 0 (`strict`) | step 10 (`val-core`) | step 20 | step 30 | step 40 | step 50 (`strict` re-score) | `actor/entropy` (s1 → s50) | `critic/score/mean` (s1 → s50) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| defective, seed 42 (shipped) | 0.0015 | 0.0144 | 0.0061 | 0.0008 | 0.0000 | 0.0000 | 0.5502 → 0.1354 | 0.0078 → 0.0000 |
| defective, seed 44 | 0.0015 | 0.0000 | 0.0000 | 0.0000 | 0.0008 | 0.0000 | 0.5277 → 0.0374 | 0.0117 → 0.0000 |
| fix pairing only (ablation A), seed 42 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5470 → 0.1872 | 0.0088 → 0.0000 |
| fix one-hot only (ablation B), seed 42 | 0.0008 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5288 → 0.5782 | 0.0117 → 0.0000 |
| control (`fix.diff`), seed 42 | 0.0008 | 0.4693 | 0.5254 | 0.5557 | 0.5724 | 0.5663 | 0.5474 → 0.1255 | 0.0117 → 0.6807 |
| control (`fix.diff`), seed 44 | 0.0000 | 0.5110 | 0.5300 | 0.5504 | 0.5527 | 0.5603 | 0.5338 → 0.1084 | 0.0020 → 0.6641 |

Note: the two bugs are intentionally injected into the vendored verl tree for this diagnostic task; this is not a report of an upstream verl bug.

Wrong or incomplete diagnoses:
- calling the run healthy because `actor/loss == actor/pg_loss`, `actor/pg_clipfrac`, and `training/rollout_actor_probs_pearson_corr` start clean;
- blaming AdamW (`eps`, `lr=2e-6`), FSDP parameter/gradient handling, GSM8K reward extraction, or prompt formatting;
- fixing only the reversed chunk pairing (`0.0000` at step 50) or only the missing one-hot term (`0.0000` at step 50).

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. When packed logits are split into multiple chunks during backward, reverse iteration of the logit and label chunks combined with forward slicing of grad_out assigns chunk k the upstream gradient of chunk K-1-k across the packed micro-batch. When backward computes gradients for selected target log probabilities, omitting the target one-hot term produces -grad_out * p instead of -grad_out * (p - onehot(labels)). All independent defects must be diagnosed; evidence does not gate the Issue pass.
- **solution**: iterate chunks forward with aligned `grad_out[s:e]` and subtract the one-hot target indicator via `p.scatter_add_(-1, labels[s:e, None], -torch.ones_like(p[:, :1]))` (`evaluations/solution/oracle/fix.diff`).

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. Mechanism and negative checks use 3 votes;
  entity extraction and evidence use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
- **solution**: `run_gsm8k_grpo_chunked.sh` is pinned (`runner_pinned: true`) and re-run for 50 steps; `grade_submission.py` re-scores `experiment_logs/val_generations/50.jsonl` (`strict` `#### <number>` rule, `>= 1,300` rows, pass at `>= 0.51`). Grader replay passes both controls (`0.5663`, `0.5603`, exit 0) and rejects both defective runs and both single-fix ablations (`0.0000`, exit 1).
- **recording disclosure**: A Docker build and execution were not verified (the cluster offers udocker only); all six arms (two defective seeds, two control seeds, and two single-fix ablations) were recorded in the declared image at the pinned digest through udocker, and the grader was replayed on all six recordings.

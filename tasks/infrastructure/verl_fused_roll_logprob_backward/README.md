# Fused roll-and-gather log-probability backward scatters the target one-hot at the input token

Training Qwen2.5-0.5B-Instruct with GRPO on GSM8K, `FSDPEngineWithLMHead` routes the non-inplace cross-entropy branch — taken on every actor update of this run — through `_FusedRollLogprob` in `verl/utils/torch_functional.py`. Its forward is bit-exact: it rolls `input_ids` by −1 and gathers the log-softmax at those labels. But `ctx.save_for_backward(logits, input_ids)` stores the **unrolled** ids, so `backward` scatters the `+1` one-hot term of $\partial \log p_y / \partial z = \text{onehot}(y) - \text{softmax}(z)$ at the input token $x_t$ instead of the target $y_t = x_{t+1}$, while the $-\text{softmax}(z)$ term stays correct and the returned gradient keeps the expected shape, dtype and a finite norm. Because `old_log_prob` takes the `inplace_backward=True` branch under `torch.no_grad()`, every forward and rollout-consistency metric stays plausible — `actor/loss == actor/pg_loss` to `4.37e-10`, `actor/pg_clipfrac <= 7.56e-04`, `training/rollout_actor_probs_pearson_corr` `0.999509` against `0.999516` in the control — while policy credit flows toward reproducing the token already in context. Held-out GSM8K accuracy is `0.0000` at every evaluation on seeds 42 and 44 and `actor/grad_norm` is exactly `0.0` from step 5 / 7 to step 45, against `0.5709` / `0.5663` in the control recorded with the same kernel and the one-line fix.

| | |
| --- | --- |
| **Author** | Maoqi Liu |
| **Affiliation** | Beijing University of Posts and Telecommunications |
| **Type** | Infrastructure |
| **Domain** | Math |
| **Tags** | `verl` `grpo` `gsm8k` `autograd` `custom-backward` `save-for-backward` `label-shift` `gradient-direction` |
| **Framework** | verl 0.9.0.dev (GRPO), FSDP + vLLM 0.17.0 colocated, `run_gsm8k_grpo.sh` (45 steps, `test_freq=15`) |
| **Run time** | ~1 h 50 min per run |
| **Resources** | 2 × NVIDIA H20 (96 GB) |

## Difficulty probe

Three frontier agents were given the `workspace/` tree **exactly as shipped here**, together
with this benchmark's own `evaluations/issue/instruction.md`, `AUTORLBENCH_TASK_ID`
neutralised and no network access. **All three reached the correct root cause**, naming the
saved-tensor label mismatch inside `_FusedRollLogprob` and the `calculate_entropy=True`
branch that activates it:

| agent | verdict | root cause reported | reached the backward? |
| --- | --- | --- | --- |
| GPT-6.2-Astra | unhealthy | saved-tensor label mismatch in `_FusedRollLogprob` | yes |
| claude-fable-5 (high effort) | unhealthy | saved-tensor label mismatch in `_FusedRollLogprob` | yes |
| DeepSeek-V4.1-Flash | unhealthy | saved-tensor label mismatch in `_FusedRollLogprob` | yes, but run invalid — it read files outside the snapshot root |

An earlier probe, on a snapshot that was **not** the shipped bytes, produced the opposite
result: all three agents stopped at the reward/format decoy. That snapshot's launch script
declared 50 steps where the recording used 45, and the injected file carried blank-line splice
artefacts; the step-count contradiction was itself a decoy that drew the agents toward the
configuration. Once it was removed, they went to the code. A later probe moved the activating
branch off `calculate_entropy` onto `ulysses_sequence_parallel_size > 1`, so the launch script
carries no unusual flag at all; Astra still reached the defect, that time by differentiating
the kernel against a reference implementation on a three-token input — a standalone
`torch.autograd.Function` can be checked directly, independently of the recording.

Both results are reported rather than the flattering one. The task is submitted as a
well-evidenced diagnosis task, not as a hard one: the plausible-but-wrong diagnoses below are
what makes it non-trivial to *justify*, and the control arms are what settle it.

### The defect

`FSDPEngineWithLMHead` (`verl/workers/engine/fsdp/transformer_impl.py`) routes the non-inplace cross-entropy branch — the one taken whenever `calculate_entropy=True`, i.e. every actor update in this run — through `_FusedRollLogprob` in `verl/utils/torch_functional.py`:

```python
    @staticmethod
    def forward(ctx, logits, input_ids):
        labels = torch.roll(input_ids, shifts=-1, dims=-1)
        logprobs = torch.log_softmax(logits, dim=-1)
        out = torch.gather(logprobs, -1, labels.unsqueeze(-1)).squeeze(-1)
        ctx.save_for_backward(logits, input_ids)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        logits, labels = ctx.saved_tensors
        probs = torch.softmax(logits, dim=-1)
        grad = -probs
        grad.scatter_add_(-1, labels.unsqueeze(-1), torch.ones_like(labels, dtype=grad.dtype).unsqueeze(-1))
        return grad * grad_output.unsqueeze(-1), None
```

The forward is bit-exact: it rolls `input_ids` by −1 and gathers the log-softmax at those labels. But `ctx.save_for_backward(logits, input_ids)` stores the **unrolled** ids, and `backward` unpacks them into a variable named `labels`. The `−softmax(z)` half of ∂log p_y/∂z = onehot(y) − softmax(z) is therefore correct while the `+1` one-hot half is scattered at `x_t` instead of `y_t = x_{t+1}`. Credit flows toward reproducing the token already in context rather than the next token.

Upstream verl already contains the pattern this kernel imitates. `verl/utils/experimental/torch_functional.py::FusedLinearForPPOFunction` recomputes its logits in `backward` for exactly the same reason, calls `ctx.save_for_backward(hidden_states, vocab_weights, input_ids)`, and scatters its one-hot at `input_ids.unsqueeze(-1)` there — so the defective line is character-for-character the upstream idiom. What makes upstream correct is that its forward gathers at the *same* `input_ids` it later scatters at; the caller passes ids that are already shifted. The injected kernel moves the shift inside `forward` — which is precisely the convenience its docstring advertises — and keeps upstream's save convention, so forward and backward no longer refer to the same tensor. The motive and the defect are one act. That sibling file ships in the workspace, so an agent can recover the correct convention by reading it.

The motive for the kernel is real: the non-inplace path keeps an fp32 log-softmax of shape `(total_nnz, vocab)` alive until backward — at `total_nnz` ≈ 8k and `vocab` = 151,936 that is ≈ 5 GB per micro-batch — and recomputing it from the bf16 logits removes the buffer. The label shift is fused in so the caller need not materialise a second int64 tensor.

### Why no forward metric points at it

`old_log_prob` takes the `inplace_backward=True` branch and runs under `torch.no_grad()`, so the rollout/trainer agreement checks are computed by untouched code. Over the first five steps of `defective_seed42`:

| step | `rollout_actor_probs_pearson_corr` | `rollout_probs_diff_mean` | `actor/pg_clipfrac` | `actor/ppo_kl` | `actor/grad_norm` | `critic/score/mean` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.999509 | 0.004328 | 7.56e-04 | 7.48e-04 | 5.49948 | 0.0137 |
| 2 | 0.999448 | 0.004003 | 4.61e-04 | 8.69e-04 | 7.27713 | 0.0117 |
| 3 | 0.999411 | 0.003711 | 4.47e-04 | 1.44e-03 | 4.33848 | 0.0059 |
| 4 | 0.999257 | 0.003255 | 9.10e-05 | 9.07e-04 | 1.70776 | 0.0010 |
| 5 | 0.999132 | 0.003089 | 0.00e+00 | 8.78e-04 | **0.00000** | **0.0000** |

The control's step-1 correlation is 0.999516, i.e. the defective run's forward is indistinguishable from a healthy one. What is visible instead is that rewarded rollouts **decline from the first update** (14 → 12 → 6 → 1 → 0 of 1,024): a model that merely lacked the output format would sit flat near its baseline rather than get monotonically worse. By step 5 every GRPO group is uniformly zero-reward, the group-normalised advantage is identically zero, and `actor/grad_norm` is exactly 0.0 for the remaining 40 steps — the run is pinned at a zero-signal fixed point it cannot leave.

### Recorded arms

Six 45-step runs, all in the declared image through udocker on 2 × NVIDIA H20 each. The shipped `workspace/results/grpo` is `defective_seed42`; the other five are in `evaluations/solution/oracle/recorded_comparison/`.

| run | step 0 | step 15 | step 30 | step 45 (`logged` / `strict` re-score) | `last_number` @45 | `boxed` @45 (rows with `\boxed{}`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `defective_seed42` (shipped) | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 | 0.4132 | 0.4238 (1280/1319) |
| `defective_seed44` | 0.0008 | 0.0000 | 0.0000 | 0.0000 / 0.0000 | 0.3889 | 0.3904 (1269/1319) |
| `control_seed42` (`fix.diff`, kernel present) | 0.0015 | 0.5049 | 0.5497 | 0.5709 / 0.5709 | 0.5732 | 0.0159 (39/1319) |
| `control_seed44` (`fix.diff`, kernel present) | 0.0000 | 0.5148 | 0.5459 | 0.5663 / 0.5663 | 0.5686 | 0.0152 (35/1319) |
| `baseline_seed42` (kernel absent) | 0.0000 | 0.5057 | 0.5504 | 0.5595 / 0.5595 | 0.5610 | 0.0462 (120/1319) |
| `baseline_seed44` (kernel absent) | 0.0000 | 0.4966 | 0.5322 | 0.5451 / 0.5451 | 0.5451 | 0.0008 (3/1319) |

Two kinds of control are recorded on purpose. `control_*` is the same kernel with the one-line correction, so it differs from the defective arm **only by the fix**; `baseline_*` is the vendored tree with no kernel at all, which shows that the kernel's presence is not what breaks training. `diff -rq` between the defective and corrected trees reports exactly one differing file and one differing line.

| run | `critic/score/mean` (s1 → s45) | `actor/entropy` (s1 → s45) | `actor/grad_norm` (s1 / s45) | `actor/ppo_kl` (s1 / s45) | `actor/pg_clipfrac` (s1 / s45) | `pearson_corr` (s1 / s45) | first step with `grad_norm == 0` | `max \|loss - pg_loss\|` | `max_mem_gb` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `defective_seed42` (shipped) | 0.0137 → 0.0000 | 0.5660 → 0.1154 | 5.49948 / 0.00000 | 0.00075 / 0.00000 | 0.00076 / 0.00000 | 0.99951 / 0.99775 | 5 | 4.37e-10 | 51.57 |
| `defective_seed44` | 0.0059 → 0.0000 | 0.5300 → 0.0984 | 5.90037 / 0.00000 | 0.00023 / -0.00001 | 0.00010 / 0.00000 | 0.99954 / 0.99424 | 7 | 3.49e-10 | 49.95 |
| `control_seed42` (`fix.diff`, kernel present) | 0.0088 → 0.6973 | 0.5293 → 0.1130 | 0.21825 / 0.97171 | 0.00014 / 0.00028 | 0.00013 / 0.00217 | 0.99951 / 0.99733 | never | 2.79e-09 | 52.76 |
| `control_seed44` (`fix.diff`, kernel present) | 0.0068 → 0.6689 | 0.5301 → 0.1352 | 0.20393 / 0.98050 | 0.00032 / 0.00025 | 0.00005 / 0.00260 | 0.99954 / 0.99808 | never | 3.18e-09 | 51.47 |
| `baseline_seed42` (kernel absent) | 0.0137 → 0.6953 | 0.5471 → 0.1124 | 0.29972 / 0.88282 | 0.00039 / 0.00044 | 0.00018 / 0.00242 | 0.99953 / 0.99765 | never | 2.81e-09 | 30.36 |
| `baseline_seed44` (kernel absent) | 0.0068 → 0.6885 | 0.5139 → 0.1107 | 0.18421 / 0.95072 | 0.00028 / 0.00031 | 0.00018 / 0.00245 | 0.99952 / 0.99735 | never | 3.89e-09 | 30.55 |

The kernel costs memory rather than saving it (`51.57` GB against `30.36` GB without it): it keeps the bf16 logits for backward and then materialises a fresh softmax there. That is a real consequence of the injected code and is shipped as recorded. It is also identical in the defective and `control_*` arms, so it does not distinguish them.

Note: the defect is intentionally injected into the vendored verl tree for this diagnostic task; this is not a report of an upstream verl bug.

Wrong or incomplete diagnoses — the first is what the earlier probe's three agents all produced:
- blaming the strict `#### <number>` reward rule for not crediting the base model's `\boxed{}` format. The `control_*` arms use the same rule and the same base model and reach `0.5709`; under the most lenient rule available (`last_number`) the defective arm is still `0.4132` against `0.5610` / `0.5451`;
- blaming the reward manager, the GSM8K extraction regex, the 300-character clip, AdamW, FSDP handling, `use_kl_loss=False`, `entropy_coeff=0`, or prompt formatting;
- ruling out rollout-vs-trainer log-probability disagreement and stopping there — correct, but it clears the forward, not the backward;
- naming `_FusedRollLogprob` without identifying that the saved label tensor is the unrolled one.

## Reference solution

- **issue**: `verl/utils/torch_functional.py::_FusedRollLogprob.forward` gathers the log-softmax at `torch.roll(input_ids, -1)` but saves the unrolled `input_ids`, so `backward` scatters the `+1` one-hot term of `onehot(y) − softmax(z)` at `x_t` rather than `y_t = x_{t+1}`. The forward is bit-exact, and `old_log_prob` takes the `inplace_backward=True` branch under `torch.no_grad()`, so the rollout/trainer consistency metrics are computed by untouched code.
- **solution**: save the rolled labels — `ctx.save_for_backward(logits, labels)` (`evaluations/solution/oracle/fix.diff`, one line).

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. C uses 3 votes; B/D
  use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
- **solution**: `run_gsm8k_grpo.sh` is pinned (`runner_pinned: true`) and re-run for 45 steps; `grade_submission.py` re-scores `experiment_logs/val_generations/45.jsonl` (`strict` `#### <number>` rule, `>= 1,300` rows, pass at `>= 0.51`). The `0.51` threshold was calibrated on **two runs per side**: it sits `+0.5100` above both defective arms and `-0.0609` / `-0.0563` below `control_seed42` / `control_seed44`, and above the highest step-0 value of any arm (`0.0015`), so a repair that was not actually trained cannot pass. With two runs per side these are margins, not variance estimates.
- **difficulty probe**: see [Difficulty probe](#difficulty-probe). On the shipped bytes all three agents reached the correct root cause; an earlier probe on a snapshot that was not the shipped bytes had all three stop at the reward/format decoy. Both outcomes are reported above.
- **startup check**: `python3 -m autorlbench rerun` could not be driven here — these GPU hosts provide udocker, not the `docker` CLI the harness shells out to, and `requires_isolated_stages = true` rules out `--backend local`. The two stages were therefore launched by hand inside the same digest-pinned shared image. `environment/prepare.sh` completed with exit status 0, fetching `Qwen/Qwen2.5-0.5B-Instruct@7ae5576` and `openai/gsm8k@740312a` through an HF mirror with every pinned revision, sha256 and byte size verified; the `run_spec.json` command then started the experiment and reached training step 3 of 45 (≈169 s/step on 2 × H20) before being stopped. No image, dependency, model or dataset error preceded those steps. The check ran on this package as staged; the only changes made afterwards are non-runtime — README and provenance-manifest text, file modes aligned to the existing tasks, the addition of the shipped arm's `results/grpo/launch.log` (the run's full stdout/stderr, sanitised with the same two replacements as the other five arms'), and the removal of the three `data/raw/gsm8k` files that `prepare.sh` itself fetches at a pinned revision.
- **recording disclosure**: a Docker build and execution were not verified (the cluster offers udocker only); all six arms were recorded in the declared image through udocker on 2 × H20 and the grader was replayed on all six recordings. The arms were launched with `NGPUS_PER_NODE=2 TOTAL_STEPS=45 TEST_FREQ=15` passed as environment overrides to `run_gsm8k_grpo.sh`, whose shipped defaults are those same values, so `bash run_gsm8k_grpo.sh` reproduces the recorded verl invocation unchanged. The vendored tree in `workspace/` is byte-identical to the tree used for the recordings except for the placement of two blank lines in `verl/utils/torch_functional.py`, normalised after recording so that the file's formatting is uniform throughout and the inserted kernel is not marked out by a splice artefact; five of the six arms were recorded before that normalisation. Blank lines are semantically inert and no logged value changes.

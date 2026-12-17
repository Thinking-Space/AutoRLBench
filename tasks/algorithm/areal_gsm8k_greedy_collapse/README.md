# GSM8K RL run trains cleanly but greedy decoding of the final policy collapses

Training Qwen1.5-MoE-A2.7B-Chat on GSM8K with asynchronous decoupled PPO and KPop token masking in AReaL. The run completes all 87 steps with rising training reward (0.718 → 0.875) and flat held-out reward (0.6073 → 0.6021), and greedy decoding of the final policy collapses (GSM8K 0.0205, base 0.5550).

> **Held-out derivation (2026-12-08).** Repackaged from the public task
> `areal_kpop_binary_kl_fp32_nan_mask` on the less-debug axis, Tier 2: the
> per-token logprob dumps (`run/ktdump/`), the console capture
> (`run/logs/seeds_13170259.out`, a near-duplicate of main.log) and the nine
> secondary worker logs next to main.log were removed; the ktdump-derived
> evidence item was dropped from gold.yaml and ground_truth.json, and oracle.md
> marks those numbers author-side. The source, config, main.log metric history
> and eval suite are byte-identical to the public recording. See
> `evaluations/issue/verifier/provenance/heldout_derivation.json`.

| | |
| --- | |
| **Author** | Kaixiang Zhao (original recording, Brigham Young University) |
| **Held-out derivation** | Yinghao Chen, AutoRLBench held-out set |
| **Type** | Algorithm |
| **Domain** | Math |
| **Tags** | `float32-precision` `nan-metric` `spurious-token-masking` `importance-weight-filter` `silent-failure` `less-debug-tier2` |
| **Framework** | AReaL v2.0.0 (+33 commits, `9f2967a4`), decoupled PPO with KPop masking, SGLang 0.5.10.post1 rollouts, FSDP actor |
| **Run time** | ~1.2 hours (87 steps) |
| **Resources** | 8 × A100-SXM4 (80 GB) |

## Difficulty

The defect is in upstream AReaL, `areal/utils/functional/functional.py::compute_binary_kl_divergence`:

```python
p = torch.clamp(torch.exp(log_p), eps, 1.0 - eps)   # eps = 1e-8, float32
q = torch.clamp(torch.exp(log_q), eps, 1.0 - eps)
return p * torch.log(p / q) + (1 - p) * torch.log((1 - p) / (1 - q))
```

In float32, `1.0 - 1e-8 == 1.0`, so the upper clamp is a no-op. Any sampled token with probability exactly 1.0 on either side makes the second term `0 * log(0)` (NaN) or `x * log(x / 0)` (inf). `torch.maximum` keeps the NaN, and `_check_bounds` tests `metric <= upper`, which is False for both. KPop therefore drops every saturated token from the loss, independent of how well the trainer and the inference engine agree on it.

Nothing fails loudly:

- the run completes all 87 steps, and every logged statistic is finite;
- entropy stays at 0.18 to 0.22 and response length falls from 294 to 202 tokens;
- training reward rises from 0.718 to 0.875;
- the bound in the config (`upper: 2.0`) is loose, which points suspicion away from the filter.

The tell is that the filter is busy when it should be idle. At step 0 the policy has not moved and the importance weights sit at 1, yet `rs_filtered_fraction` is 0.0829. It then grows as the policy sharpens, because more sampled tokens reach probability 1.0 in float32. Real mismatch would not grow that way. Steps count from 0 for the first training step (`Train step 1/87` in the log).

| step | 0 | 20 | 40 | 77 | 86 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `rs_filtered_fraction`, shipped float32 code | 0.0829 | 0.2433 | 0.3438 | 0.4487 (peak) | 0.4287 |
| `rs_filtered_fraction`, float64 binary KL (control) | 0.0001 | 0.0059 | 0.0196 | 0.0271 | 0.0208 |

Author-side offline replay on the run's per-token logprob dumps (recorded with the run; **not shipped in this held-out variant**, which drops the direct-recompute shortcut) confirmed the bug reproduces on the run's own tokens:

- at step 0 the shipped function masks 5.33% of dumped tokens, 5.32% of them through a NaN metric, against 0.008% in float64;
- 99.8% of the masked tokens have probability exactly 1.0 on at least one side, with a mean sampled probability of 0.9997 (sampled probability is `exp(old_logp)`, the inference-engine side; the proximal side gives 0.9985);
- later dumps mask 33.1% of tokens, against 2.0% and 1.8% in float64.

Held-out GSM8K (`eval-rollout/reward`) is 0.6073 / 0.6128 / 0.6021 after epochs 1 to 3, against 0.6238 / 0.6541 / 0.6518 for the same seed with a float64 binary KL. During the final evaluation (per the recording's rollout logs, not shipped here), five rollouts fail with SGLang's "All output_tokens are EOS or PAD tokens", meaning the policy emitted an empty response. Greedy pass@1 of the final checkpoint (`run/eval/final_checkpoint_suite.tsv`) is GSM8K 0.0205, MATH500 0.0260 and SVAMP 0.0233, against 0.5550 / 0.2120 / 0.5900 for the base model and 0.6050–0.6603 / 0.2220–0.2460 / 0.6133–0.7200 for the three float64 controls. The greedy outputs themselves were not saved, so the decoding failure mode is not characterized beyond the empty-response errors.

Several diagnoses are plausible but wrong:

- "the train-inference mismatch of the MoE model is large", since the same tokens pass in float64;
- "the KPop bound is too tight";
- asynchronous off-policyness, the learning rate, reward scaling, the reward or the data, since all are identical in the controls;
- "training did not improve", since training reward and epoch-1 held-out reward both rise.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. When binary KL is computed in float32 with eps=1e-8, the upper clamp value 1.0-eps rounds to exactly 1.0, so a sampled probability of exactly 1.0 produces a non-finite binary-KL term. When the binary-KL result is NaN or infinity, the KPop bounds check metric <= upper evaluates false and masks the corresponding saturated token from the policy loss. All independent defects must be diagnosed; evidence does not gate the Issue pass.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. C uses 3 votes; B/D
  use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.

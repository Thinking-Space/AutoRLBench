# IcePop mask window narrower than the train-inference ratio spread

Training Qwen1.5-MoE-A2.7B-Chat on GSM8K with asynchronous decoupled PPO and IcePop token masking in AReaL. The launcher narrows the mask window from the shipped [0.5, 5] to [0.67, 1.5]. About 42 steps in, the masked token fraction runs away (0.0161 at step 0 to 0.750 at step 73), entropy and response length blow up, and held-out GSM8K falls from 0.6448 after epoch 1 to 0.5777 at the end, against 0.653 with the shipped window.

| | |
| --- | --- |
| **Author** | Kaixiang Zhao |
| **Affiliation** | Brigham Young University |
| **Type** | Configuration |
| **Domain** | Math |
| **Tags** | `token-masking` `importance-weight-window` `train-inference-mismatch` `entropy-blowup` `delayed-collapse` |
| **Framework** | AReaL v2.0.0 (+33 commits, `9f2967a4`), decoupled PPO with IcePop masking, SGLang 0.5.10.post1 rollouts, FSDP actor |
| **Run time** | ~1.6 hours (87 steps) |
| **Resources** | 8 × A100-SXM4 (80 GB) |

## Difficulty

The defect is two Hydra overrides at the end of `run.sh`:

```bash
    actor.rejection_sampling.lower=0.67 \
    actor.rejection_sampling.upper=1.5
```

They replace the window that `examples/math/gsm8k_icepop.yaml` ships (`lower: 0.5`, `upper: 5.0`). With `level: token`, `action: mask` and `metric: ratio`, the policy loss drops every token whose behaviour importance weight `exp(prox_logp - old_logp)` falls outside the window. In this run that weight carries two things. One is the logprob gap between the FSDP trainer and the SGLang engine on a MoE model. The other is up to one policy version of asynchronous drift (`max_head_offpolicyness: 2`, proximal staleness 1.0). Both spread widest on sampled low-probability tokens. Nothing fails loudly:

- the run completes all 87 steps with no worker error or OOM;
- training reward rises from 0.736 to 0.807;
- held-out accuracy after epoch 1 (0.6448) matches the control (0.627 and 0.625).

Steps are counted from 0 for the first training step, which the log prints as `Train step 1/87`. The failure starts in epoch 2. In all three recorded seeds, the masked fraction first exceeds 0.10 at step 42 or 43. It then feeds on itself alongside entropy and response length (`no_eos_ratios` stays at or below 0.0195, so this is not truncation):

| step | 0 | 20 | 40 | 43 | 52 | 65 | 73 | 86 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rs_filtered_fraction`, window [0.67, 1.5] | 0.0161 | 0.0493 | 0.0737 | 0.1075 | 0.3494 | 0.7025 | 0.7500 | 0.6724 |
| `rs_filtered_fraction`, window [0.5, 5] (control) | 0.0041 | 0.0323 | 0.0386 | 0.0409 | 0.0372 | 0.0426 | 0.0415 | 0.0459 |
| `entropy/avg`, window [0.67, 1.5] | 0.184 | 0.173 | 0.644 | 1.909 | 1.903 | 5.921 | 0.211 | 0.482 |
| `entropy/avg`, window [0.5, 5] (control) | 0.182 | 0.138 | 0.108 | 0.105 | 0.091 | 0.108 | 0.095 | 0.099 |
| `seq_len/avg`, window [0.67, 1.5] | 284 | 297 | 312 | 352 | 456 | 546 | 552 | 489 |
| `seq_len/avg`, window [0.5, 5] (control) | 291 | 263 | 232 | 226 | 226 | 222 | 218 | 219 |

Entropy peaks at 5.92 (step 65) against at most 0.23 in the control, and `seq_len/avg` peaks at 600 (step 68) while the control falls to 219.

The frozen per-token dumps (`run/ktdump/`, indices 0, 1180 and 2340) contain the inference-engine and proximal logprobs, so the window's effect can be checked on the run's own tokens:

- at step 0, 1.81% of tokens fall outside [0.67, 1.5], against 0.51% outside [0.5, 5];
- sampled tokens with probability below 0.5 make up 8.8% of tokens but 83.5% of the masked ones;
- in the index-1180 dump (policy version 52), 48.4% of the dumped tokens are masked and their mean sampled-token probability has fallen from 0.898 to 0.544.

The final checkpoint is still above the base model on GSM8K (greedy pass@1 0.6073 against 0.5550), so "the run did not learn" is wrong. On MATH500, Minerva and Olympiad it falls below the base model (0.1360 / 0.0221 / 0.0208, against 0.2120 / 0.0404 / 0.0490). The control's final checkpoints score 0.6634 and 0.6513 on GSM8K, and 0.2460 and 0.2520 on MATH500.

Several diagnoses are plausible but wrong, because each factor is identical in the healthy control:

- the MoE model or a train-inference mismatch in general;
- asynchronous off-policyness;
- the learning rate (3e-6);
- `reward_scaling: 10`;
- the clip range (0.2 / 0.28);
- the 1024-token generation limit;
- the reward function or the data;
- the xccl weight sync.

The control's resolved `config.yaml` differs from this run's only in `rejection_sampling.lower/upper`, plus an unused vLLM flag.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. The configured IcePop acceptance band [0.67, 1.5] masks tokens whose behaviour importance ratio exp(prox_logp - old_logp) lies outside that band, removing them from the policy loss. Under the recorded MoE train-inference logprob spread and asynchronous policy staleness, the narrower band causes the masked-token fraction to grow and removes an increasing share of the training signal, leading to policy degeneration. Independent defects are scored separately in `defect_recall`; evidence does not gate `core_pass`.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `core_pass`: correct verdict, all required defect entities and mechanisms,
  and no endorsed contradictory claim. C uses 3 votes; B/D use 1. Evidence is
  non-blocking; `strict_pass`, `defect_recall` and `tiered_score` remain diagnostic.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.

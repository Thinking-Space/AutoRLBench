# Recorded comparison

Six 50-step runs recorded in the declared `verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12`
image (`verlai/verl:vllm017.latest` at the pinned digest) through udocker on 1 × A100-SXM4-80GB
each (`run_gsm8k_grpo_chunked.sh`, `TOTAL_STEPS=50`, `TEST_FREQ=10`). The shipped
`workspace/results/run1` is `defective_seed42`; the remaining five runs live here.

## Held-out accuracy (`val-core/openai/gsm8k/acc/mean@1` and step-50 `strict` re-score)

| run | step 0 | step 10 | step 20 | step 30 | step 40 | step 50 (`logged` / `strict` re-score) | `last_number` @50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `defective_seed42` (shipped) | 0.0015 | 0.0144 | 0.0061 | 0.0008 | 0.0000 | 0.0000 / 0.0000 | 0.0864 |
| `defective_seed44` | 0.0015 | 0.0000 | 0.0000 | 0.0000 | 0.0008 | 0.0000 / 0.0000 | 0.2714 |
| `ablation_fixA_seed42` (pairing fixed, one-hot omitted) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 | 0.4647 |
| `ablation_fixB_seed42` (one-hot restored, pairing reversed) | 0.0008 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 | 0.4117 |
| `control_seed42` (`fix.diff`) | 0.0008 | 0.4693 | 0.5254 | 0.5557 | 0.5724 | 0.5663 / 0.5663 | 0.5648 |
| `control_seed44` (`fix.diff`) | 0.0000 | 0.5110 | 0.5300 | 0.5504 | 0.5527 | 0.5603 / 0.5603 | 0.5618 |

## Optimization and decoy metrics

| run | `critic/score/mean` (s1 → s50) | `actor/entropy` (s1 → s50) | `actor/grad_norm` (s1 / s50) | `actor/ppo_kl` (s1 / s50) | `actor/pg_clipfrac` (s1 / s50) | `pearson_corr` (s1 / s50) | `max \|loss - pg_loss\|` | `max_mem_gb` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `defective_seed42` | 0.0078 → 0.0000 | 0.5502 → 0.1354 | 2.0957 / 0.0000 | 0.00012 / -0.00131 | 0.00008 / 0.00000 | 0.99952 / 0.95465 | 9.31e-10 | 30.71 |
| `defective_seed44` | 0.0117 → 0.0000 | 0.5277 → 0.0374 | 3.2566 / 0.0000 | 0.00020 / 0.00005 | 0.00019 / 0.00000 | 0.99952 / 0.97924 | 4.66e-10 | 30.66 |
| `ablation_fixA_seed42` | 0.0088 → 0.0000 | 0.5470 → 0.1872 | 1.9006 / 0.0000 | 0.00031 / -0.00000 | 0.00025 / 0.00000 | 0.99952 / 0.99907 | 1.24e-10 | 26.02 |
| `ablation_fixB_seed42` | 0.0117 → 0.0000 | 0.5288 → 0.5782 | 0.6072 / 0.0000 | 0.00010 / -0.00000 | 0.00006 / 0.00000 | 0.99951 / 0.99955 | 1.16e-10 | 29.22 |
| `control_seed42` | 0.0117 → 0.6807 | 0.5474 → 0.1255 | 0.2707 / 1.1400 | 0.00082 / 0.00035 | 0.00036 / 0.00233 | 0.99952 / 0.99736 | 4.37e-09 | 25.89 |
| `control_seed44` | 0.0020 → 0.6641 | 0.5338 → 0.1084 | 0.0807 / 0.9140 | 0.00015 / 0.00029 | 0.00003 / 0.00285 | 0.99953 / 0.99680 | 2.33e-09 | 25.95 |

Grader replay (`grade_submission.py`, `strict` rule, `>= 0.51`):
- `control_seed42`, `control_seed44`: **exit 0** (`0.5663`, `0.5603`).
- `defective_seed42`, `defective_seed44`, `ablation_fixA_seed42`, `ablation_fixB_seed42`: **exit 1** (`0.0000` each).

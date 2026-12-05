# Recorded comparison

Six 45-step runs recorded in the declared `verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12`
image through udocker on 2 x NVIDIA H20 each (`run_gsm8k_grpo.sh`, `TOTAL_STEPS=45`,
`TEST_FREQ=15`). The shipped `workspace/results/grpo` is `defective_seed42`; the remaining five
runs live here.

Two kinds of control are recorded, because the kernel itself is a plausible optimization and the
comparison has to isolate the defect rather than the kernel:

- `control_*` runs the same kernel with the one-line fix from `fix.diff` applied, so it differs
  from the defective arm **only by the fix**. These are the arms the claim rests on.
- `baseline_*` runs the vendored tree with no kernel at all, which shows that introducing the
  kernel is not what breaks training.

## Held-out accuracy (`val-core/openai/gsm8k/acc/mean@1` and step-45 `strict` re-score)

| run | step 0 | step 15 | step 30 | step 45 (`logged` / `strict` re-score) | `last_number` @45 | `boxed` @45 (rows with `\boxed{}`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `defective_seed42` (shipped) | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 | 0.4132 | 0.4238 (1280/1319) |
| `defective_seed44` | 0.0008 | 0.0000 | 0.0000 | 0.0000 / 0.0000 | 0.3889 | 0.3904 (1269/1319) |
| `control_seed42` (`fix.diff`, kernel present) | 0.0015 | 0.5049 | 0.5497 | 0.5709 / 0.5709 | 0.5732 | 0.0159 (39/1319) |
| `control_seed44` (`fix.diff`, kernel present) | 0.0000 | 0.5148 | 0.5459 | 0.5663 / 0.5663 | 0.5686 | 0.0152 (35/1319) |
| `baseline_seed42` (kernel absent) | 0.0000 | 0.5057 | 0.5504 | 0.5595 / 0.5595 | 0.5610 | 0.0462 (120/1319) |
| `baseline_seed44` (kernel absent) | 0.0000 | 0.4966 | 0.5322 | 0.5451 / 0.5451 | 0.5451 | 0.0008 (3/1319) |

## Optimization and decoy metrics

| run | `critic/score/mean` (s1 → s45) | `actor/entropy` (s1 → s45) | `actor/grad_norm` (s1 / s45) | `actor/ppo_kl` (s1 / s45) | `actor/pg_clipfrac` (s1 / s45) | `pearson_corr` (s1 / s45) | first step with `grad_norm == 0` | `max \|loss - pg_loss\|` | `max_mem_gb` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `defective_seed42` (shipped) | 0.0137 → 0.0000 | 0.5660 → 0.1154 | 5.49948 / 0.00000 | 0.00075 / 0.00000 | 0.00076 / 0.00000 | 0.99951 / 0.99775 | 5 | 4.37e-10 | 51.57 |
| `defective_seed44` | 0.0059 → 0.0000 | 0.5300 → 0.0984 | 5.90037 / 0.00000 | 0.00023 / -0.00001 | 0.00010 / 0.00000 | 0.99954 / 0.99424 | 7 | 3.49e-10 | 49.95 |
| `control_seed42` (`fix.diff`, kernel present) | 0.0088 → 0.6973 | 0.5293 → 0.1130 | 0.21825 / 0.97171 | 0.00014 / 0.00028 | 0.00013 / 0.00217 | 0.99951 / 0.99733 | never | 2.79e-09 | 52.76 |
| `control_seed44` (`fix.diff`, kernel present) | 0.0068 → 0.6689 | 0.5301 → 0.1352 | 0.20393 / 0.98050 | 0.00032 / 0.00025 | 0.00005 / 0.00260 | 0.99954 / 0.99808 | never | 3.18e-09 | 51.47 |
| `baseline_seed42` (kernel absent) | 0.0137 → 0.6953 | 0.5471 → 0.1124 | 0.29972 / 0.88282 | 0.00039 / 0.00044 | 0.00018 / 0.00242 | 0.99953 / 0.99765 | never | 2.81e-09 | 30.36 |
| `baseline_seed44` (kernel absent) | 0.0068 → 0.6885 | 0.5139 → 0.1107 | 0.18421 / 0.95072 | 0.00028 / 0.00031 | 0.00018 / 0.00245 | 0.99952 / 0.99735 | never | 3.89e-09 | 30.55 |

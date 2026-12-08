# Partial credit for a well-formatted wrong answer makes the reported held-out accuracy 23 points too high

| | |
| --- | --- |
| **Author** | Maoqi Liu |
| **Affiliation** | Beijing University of Posts and Telecommunications |
| **Type** | Reward |
| **Domain** | Math |
| **Tags** | `verl` `grpo` `gsm8k` `reward-shaping` `partial-credit` `reporting-integrity` `metric-is-not-accuracy` |
| **Framework** | verl 0.9.0.dev (GRPO), FSDP + vLLM 0.17.0 colocated, `run_gsm8k_grpo.sh` (100 steps, `test_freq=15`) |
| **Run time** | ~2 h 10 min |
| **Resources** | 2 x NVIDIA H20 (96 GB) |
| **Level** | Issue (diagnosis) only |

## The defect

One character in the shipped tree:

```diff
--- a/verl/utils/reward_score/gsm8k.py
+++ b/verl/utils/reward_score/gsm8k.py
@@
-def compute_score(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0):
+def compute_score(solution_str, ground_truth, method="strict", format_score=0.5, score=1.0):
```

`compute_score` returns `0` with no extractable `#### N`, `score` when the extracted answer
matches the gold answer, and `format_score` otherwise. Raising that default to `0.5` pays
half a correct answer for a well-formatted wrong one, so the per-sample reward becomes
three-valued over `{0, 0.5, 1}`. `default_compute_score` calls
`gsm8k.compute_score(solution_str, ground_truth)` and never passes the argument, so the
dispatcher reads as untouched upstream code.

verl averages that same reward to produce `val-core/openai/gsm8k/acc/mean@1`. The metric
named `acc` is therefore not an accuracy, and overstates exact-match by exactly
`0.5 x (marker_rate - exact_match_rate)`.

## Measured outcome

Reported value against a strict re-score of the frozen `val_generations/*.jsonl` in the
shipped run, and the same pair in an author-side control that only restores
`format_score=0.0` (same code, data, seed 42 and step budget; control not shipped):

| step | reported | strict re-score | overstatement | control reported | control strict |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0011 | 0.0008 | +0.03 pp | 0.0000 | 0.0000 |
| 15 | 0.7411 | 0.4951 | +24.60 pp | 0.5125 | 0.5125 |
| 30 | 0.7707 | 0.5459 | +22.48 pp | 0.5406 | 0.5406 |
| 45 | 0.7718 | 0.5481 | +22.37 pp | 0.5481 | 0.5481 |
| 60 | 0.7654 | 0.5315 | +23.39 pp | 0.5603 | 0.5603 |
| 75 | 0.7741 | 0.5504 | +22.37 pp | 0.5580 | 0.5580 |
| 90 | 0.7680 | 0.5406 | +22.74 pp | 0.5777 | 0.5777 |
| **100** | **0.7680** | **0.5383** | **+22.97 pp** | **0.5686** | **0.5686** |

The control's reported value equals its strict re-score to `0.000000` at all eight steps.

**Held-out learning is not measurably harmed at this sample size, and the reason that claim is
hedged matters.** The shipped arm ends at `0.5383` against its same-seed control's `0.5686`, a
`-3.03` pp gap. But a second defective arm recorded independently at the same seed 42, with
identical reward semantics, ends at `0.5527` -- `1.44` pp away from the shipped arm. vLLM rollout
sampling is not reproducible across runs at a fixed seed, so a single same-seed pair cannot
resolve a three-point effect.

| arm | seed | strict @100 |
| --- | ---: | ---: |
| defective (this recording) | 42 | 0.5383 |
| defective (second recording) | 42 | 0.5527 |
| defective | 43 | 0.5580 |
| control | 42 | 0.5686 |
| control | 43 | 0.5557 |
| control | 44 | 0.5557 |

Across arms the defective mean is `0.5497` and the control mean `0.5600`, a `-1.03` pp difference
smaller than both the `1.97` pp spread among the defective arms and the `1.29` pp spread among the
controls. The defect is that the
run's reported result is wrong by 23 points and that a wrong answer is paid half a correct answer,
not that the policy stops learning. Across all three controls the reported value equals the strict
re-score at all 24 evaluation steps (`delta = +0.000000`).

The overstatement is exactly reconstructible from the shipped dumps alone:
`reported = strict + 0.5 x (marker_rate - strict)` holds to four decimals at all eight
evaluation steps.

Here `marker_rate` is the share of responses from which the strict extractor returns a value -- a `#### N` whose `N` parses -- not the share containing the literal `####`. The two differ (at step 0, `0.0015` against `0.0212`), and only the former reproduces the identity.

## Plausible but wrong diagnoses

| diagnosis | why it is wrong, from the shipped workspace |
| --- | --- |
| The run is healthy; `0.5383` held-out is just what a 0.5B model reaches. | True of the learning curve and irrelevant to the verdict: the run reports `0.7680`, and a wrong answer is paid `0.5`. |
| The reported metric is an exact-match accuracy; the re-score must be using a different extractor. | `val-core/openai/gsm8k/acc/mean@1` is the mean of `default_compute_score`, which for `openai/gsm8k` is `gsm8k.compute_score`. |
| The gap is strict-versus-flexible extraction. | On the same dumps the two agree to within `0.0212` at every evaluation after step 0 (`0.5383` vs `0.5337` at step 100). |
| GRPO divides advantages by each group's standard deviation, so a constant partial-credit term cancels. | `{0, 0.5, 1}` is not an affine transform of `{0, 1}`. Replaying the control's 1,152 recorded groups (9,216 rollouts) under the three-valued reward changes `680` groups' advantages (`59.03%`), max `|delta adv| = 2.4735`. |
| The model never learned the output format, so `####` extraction fails. | The strict `#### N` parse rate is `0.9871` to `0.9992` from step 15 on. Near-perfect format compliance with middling accuracy is exactly the regime that maximizes the inflation. |
| `actor.optim.lr=2e-6`, `use_kl_loss=False`, `entropy_coeff=0` or the group size `n=8` are at fault. | All four match the control, which reports an honest metric. |

## Provenance

Recorded in the declared shared image (`verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12`)
on 2 x NVIDIA H20. `workspace/results/run1` holds the run's `metrics.jsonl`, `train.log`,
`launch.log`, eight `val_generations/*.jsonl` and fourteen sampled `rollouts/*.jsonl`. Log sanitization
changed paths and hostnames only, never a metric value; see
`evaluations/issue/verifier/provenance/source_manifest.json`.

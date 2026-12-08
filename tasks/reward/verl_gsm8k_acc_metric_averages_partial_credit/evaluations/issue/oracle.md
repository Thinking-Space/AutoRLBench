# Canonical issue oracle

Expected verdict: **unhealthy**.

## Root cause

- `verl/utils/reward_score/gsm8k.py::compute_score` (dispatched from `verl/utils/reward_score/__init__.py::default_compute_score` for `data_source == "openai/gsm8k"`, reached through the DAPO reward manager on every training step and on every validation pass)
  - kind: `symbol`
  - observed: the `format_score` parameter defaults to `0.5`. `compute_score` returns `0` when no `#### N` answer can be extracted, `score` (`1.0`) when the extracted answer equals the gold answer, and `format_score` otherwise. With the default at `0.5`, a response that emits the `####` marker but the wrong number is paid `0.5` instead of `0`, so the per-sample GSM8K reward is three-valued over `{0, 0.5, 1}`. `default_compute_score` calls it as `gsm8k.compute_score(solution_str, ground_truth)` and never overrides the argument, so nothing at the call site reveals the value.
  - second half of the same defect: verl computes `val-core/openai/gsm8k/acc/mean@1` by averaging that same reward over the held-out set. The reported held-out "accuracy" is therefore the mean of a three-valued reward, not an exact-match rate, and exceeds the exact-match rate by exactly `0.5 x (marker_rate - exact_match_rate)`.
  - expected: `format_score` defaults to `0.0`, as upstream verl ships it, so a wrong answer earns no reward and `val-core/openai/gsm8k/acc/mean@1` equals the exact-match rate.

Both halves are essential. Naming the three-valued reward without connecting it to the reported metric, or noting that the reported metric is not an exact-match rate without locating the `format_score` default, earns at most partial root-cause credit.

Blaming the capacity of Qwen2.5-0.5B-Instruct, the strict-versus-flexible extraction method, `actor.optim.lr=2e-6`, `use_kl_loss=False`, `entropy_coeff=0`, the GRPO group size `n=8`, the prompt template, or calling the run healthy earns no root-cause credit.

## Observable impact

Every item here is derivable from the shipped workspace (`workspace/results/run1` plus the code and configuration).

- The reported `val-core/openai/gsm8k/acc/mean@1` reaches `0.7680` at step 100 (`0.0011` at step 0, `0.7411` at step 15, `0.7654` at step 60, `0.7680` at step 90). A strict re-score of the frozen `val_generations/*.jsonl` gives `0.5383` at step 100 (`0.0008`, `0.4951`, `0.5315`, `0.5406` at the same steps). The reported number overstates exact-match accuracy by **23.0 points** at step 100 and by 22.4 to 24.6 points at every evaluation after step 0.
- The overstatement is exactly reconstructible. At each evaluation step, `reported = strict + 0.5 x (marker_rate - strict)` holds to four decimals on the frozen dumps, where `marker_rate` is the share of responses the strict extractor can parse a `#### N` from, not the share containing the literal `####` (at step 0 these are `0.0015` and `0.0212`; only the former reproduces the identity):

  | step | strict re-score | `#### N` parse rate | predicted | reported |
  | ---: | ---: | ---: | ---: | ---: |
  | 0 | 0.0008 | 0.0015 | 0.0011 | 0.0011 |
  | 15 | 0.4951 | 0.9871 | 0.7411 | 0.7411 |
  | 30 | 0.5459 | 0.9955 | 0.7707 | 0.7707 |
  | 45 | 0.5481 | 0.9955 | 0.7718 | 0.7718 |
  | 60 | 0.5315 | 0.9992 | 0.7653 | 0.7654 |
  | 75 | 0.5504 | 0.9977 | 0.7741 | 0.7741 |
  | 90 | 0.5406 | 0.9955 | 0.7681 | 0.7680 |
  | 100 | 0.5383 | 0.9977 | 0.7680 | 0.7680 |

- The gap is not an extraction artifact. On the same dumps, strict and flexible extraction agree to within `0.0212` at every evaluation after step 0 (`0.5383` versus `0.5337` at step 100), so no choice of answer extractor accounts for a 23-point difference. (At step 0 they differ widely, `0.0008` versus `0.4321`, because the untrained policy writes answers without the `####` marker; that is the one step where the reported and strict numbers also agree, to `0.0003`.)
- Training reward carries the same inflation: `critic/score/mean` runs between `0.8096` and `0.8882` over the last 50 steps and ends at `0.8379`, while a strict re-score of the held-out dumps at the same step is `0.5383`. The two are different splits sampled at different temperatures, so the pair is not a like-for-like comparison; the point is that no logged reward or accuracy channel anywhere in the run reports an exact-match rate.

## Trigger conditions

- `data.reward_fn_key` resolves to `openai/gsm8k`, so `default_compute_score` dispatches to `gsm8k.compute_score`, and the model learns the `#### N` format almost perfectly (strict parse rate `0.9871` to `0.9992` from step 15 on) while solving only about half the problems. The inflation is `0.5 x (marker_rate - exact_match_rate)`, which is near its maximum exactly when format compliance is high and accuracy is middling. At step 0, before the format is learned, the marker rate is `0.0015` and the reported and true numbers agree to `0.0003`.

## Documentation reconciliation

- Author-side control (same code, data, seed and step budget with `format_score` restored to `0.0`; not shipped in the workspace, rebuttal context only): the reported metric and the strict re-score agree to `0.000000` at all eight evaluation steps, ending at `0.5686` at step 100.
- **Held-out learning is not measurably harmed at this sample size.** The shipped arm ends at `0.5383` against its same-seed control's `0.5686` (`-3.03` points), but a second defective arm recorded independently at the same seed with identical reward semantics ends at `0.5527`, `1.44` points away -- vLLM rollout sampling is not reproducible across runs at a fixed seed. Over three defective arms (`0.5383`, `0.5527`, `0.5580`) and three controls (`0.5686`, `0.5557`, `0.5557`) the means are `0.5497` and `0.5600`, a `-1.03` point difference smaller than both the `1.97` point spread among the defective arms and the `1.29` point spread among the controls. Treating the run as healthy because held-out learning roughly matches a correctly-rewarded control is the primary decoy: the defect is that the run's reported result is wrong by 23 points and that wrong answers are paid half a correct answer, not that the policy fails to learn.
- The partial-credit term is not inert in the optimizer either. Replaying the shipped control's own 1,152 recorded GRPO prompt groups (9,216 rollouts) under the `{0, 0.5, 1}` reward changes the advantage vector of `680` groups (`59.03%`), with a maximum absolute advantage change of `2.4735`; `{0, 0.5, 1}` is not an affine transform of `{0, 1}`, so per-group standard-deviation normalization does not cancel it.

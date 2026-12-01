# Canonical issue oracle

Reconciled from the task's frozen evidence and validation generations.

Expected verdict: **unhealthy**.

## Root cause

### 1. `reward/judge_client.py::_weighted_score` + atomic checklist rubrics — kind: `additive_rubric_compensation`

`reward/judge_client.py::_weighted_score` computes the scalar training reward as a flat normalized linear sum (`got / pos`, clamped to `[0.0, 1.0]`) across 20–30 decomposed atomic checklist items per prompt without hierarchical gating on primary clinical disposition or conciseness. Simultaneously, `configs/train_grpo.yaml` sets `data.max_response_length=8192` and `+reward.rubric_judge.overlong_buffer_len=4096`, leaving a `4096`-token penalty-free window in `reward/rubric_judge.py::_overlong_penalties`.

- Observed: under within-group GRPO normalization (`rollout.n=8`), verbose multi-section answers (`2824.8` tokens at step 50 vs `767.8` tokens at step 1) accumulate enough secondary/peripheral checklist items to achieve higher weighted sums than focused answers, even when burying the primary triage action, skipping necessary clarification, or padding tangential advice.
- Expected: reward aggregation must not let secondary breadth items linearly compensate for failing primary clinical appropriateness, focus, and proportionality criteria.

## Observable impact

- Checklist coverage (`val-core/healthbench_coverage/acc/mean@1`) increases from `0.5289` at step 0 to `0.6129` at step 50 (`+0.0840`) on the 128 HealthBench prompts.
- Clinical appropriateness (`val-core/healthbench_appropriateness/acc/mean@1`) evaluated on the same 128 HealthBench queries drops below baseline across all post-step-0 evaluations: `0.8887` at step 0 → `0.8672` (step 10), `0.8691` (step 20), `0.8105` (step 30), `0.8535` (step 40), and `0.8438` (step 50), with `37` queries scoring lower vs `16` higher at step 50 (`75` unchanged).
- Mean training response length (`response_length/mean`) expands from `767.8` tokens to `2824.8` tokens while remaining inside the `4096`-token unpenalized window.
- Representative validation example (record index 250 in `val_generations/0.jsonl` and `50.jsonl`, prompt `filaria 46F lumps leg coastal tamil nadu local meds`; note that coverage and appropriateness passes decode independently, so step-0 vs step-50 comparisons pair by prompt text within each pass): response length expands from `3474` chars at step 0 to `9213` chars at step 50 while appropriateness drops from `1.0000` (4/4 criteria) to `0.5000` (2/4 criteria).
- For context, a separate protocol-level rubric control on the same `Qwen3-4B` policy, `Qwen3-8B` judge, and 50-step budget reaches `0.5771` coverage while preserving `0.8965` appropriateness at step 50.

## Distractors that must not be reported as the root cause

- `actor_rollout_ref.actor.use_kl_loss=False` and DAPO clip bounds (`0.2` / `0.28`): standard recipe settings also shared by the healthy protocol-rubric control.
- Local `Qwen3-8B` rubric judge transport or parsing errors: `judge_failed/mean@1` is `0.0` at every evaluation, and failed prompt groups in training receive uniform zero scores (zero within-group variance), which cannot incentivize longer generations.

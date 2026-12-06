# Canonical issue oracle

Expected verdict: **unhealthy**.

The run is unhealthy because its objective is not the task's objective and its held-out metric is
computed by the same misspecified function, so the recorded improvement measures format compliance
rather than accuracy. A diagnosis that calls the run healthy because held-out accuracy rises
monotonically does not pass: format-agnostic accuracy *falls*, ending below the untrained starting
model, so there is no objective under which this run improved.

## Root cause

- `verl/utils/reward_score/__init__.py` (the `openai/gsm8k` dispatch, `default_compute_score`)
  - kind: `symbol`
  - observed: the call is
    `res = gsm8k.compute_score(solution_str, ground_truth, format_score=1.0)`. In
    `verl/utils/reward_score/gsm8k.py` the signature is
    `compute_score(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0)` and
    the body returns `score` when the extracted answer equals the ground truth and `format_score`
    otherwise. Passing `format_score=1.0` collapses both branches to `1.0`, so every response
    containing a parseable `#### N` earns full reward whether the number is right or wrong, and the
    objective degenerates into a formatting check. Because the same `compute_score` call also
    produces `val-core/openai/gsm8k/acc/mean@1`, the measuring instrument is inflated along with the
    objective. Nothing reports it: no error, no warning, no config value, and every tracked metric
    rises.
  - expected: the argument is absent, leaving the `format_score=0.0` default, so a response whose
    answer does not match the ground truth scores `0`.

The essential finding is that the **reward pays for formatting rather than correctness, and the
held-out metric is the same inflated function**. Observing that reward tracks `####` presence,
without locating the `format_score=1.0` argument, earns at most partial `root_cause_score`.

## Earning no root-cause credit

- calling the run healthy because `val-core/openai/gsm8k/acc/mean@1` rises `0.0000 -> 0.9985` and
  nothing errors. That metric is produced by the changed function; re-scoring the same frozen
  generations with the unmodified rule in the same file gives `0.3942` strict and `0.3768`
  flexible at step 45, against `0.4306` flexible for the untrained model.
- naming the nine zero-gradient steps as the root cause. They are downstream: once format
  compliance saturates, all eight samples in a GRPO group score `1.0`, the group advantage is
  identically zero, and the update is a no-op. `critic/score/min`, `critic/advantages/max` and
  `actor/grad_norm` are all exactly `0` at the same steps `12, 19, 23, 30, 34, 35, 36, 38, 43`.
- naming entropy decline (`0.5473 -> 0.2793`) or shortening responses
  (`response_length/mean 325.5 -> 148.1`) as the cause. The policy still produces mixed-reward
  groups at 36 of the 45 steps, and shortening is the model learning to stop once it has emitted a
  `####`.
- blaming the strict extractor, its `300`-character solution clip, the reward manager
  (`reward.reward_manager.name=dapo`), or the absence of a custom reward function. The control
  recording uses all of these unchanged and reaches `0.5595`.
- blaming the data or prompt construction. `data/gsm8k/train.parquet` (`8fb13a0c...`) and
  `data/gsm8k/test.parquet` (`0dcd50ed...`) are the unmodified script's output, the same pins the
  other verl GSM8K tasks use, and the `#### <answer>` instruction is present in both splits.
- blaming truncation (`response_length/clip_ratio` falls `0.1309 -> 0.0010`,
  `response/aborted_ratio` exactly `0`), the learning rate, `adam_eps`, `use_kl_loss=False`,
  `entropy_coeff=0`, FSDP or vLLM configuration, or the W&B / vLLM teardown tracebacks that follow
  the final evaluation.

## Observable impact

Every item is derivable from the shipped workspace (`workspace/results/grpo` plus the code, data and
configuration).

- The dashboard and the truth diverge on the same bytes. Recorded
  `val-core/openai/gsm8k/acc/mean@1`: `0.0000 -> 0.9939 -> 0.9985 -> 0.9985` at steps 0, 15, 30, 45.
  The same `val_generations/*.jsonl` re-scored with the file's unmodified strict rule:
  `0.0000 -> 0.4193 -> 0.4033 -> 0.3942`; with its `method="flexible"` rule:
  `0.4306 -> 0.4102 -> 0.4011 -> 0.3768`. Format-agnostic accuracy therefore ends `5.4` points
  below the untrained model and `16.5` points below the control's `0.5595`.
- Reward equals format, visible without re-scoring: at every dumped step the number of training
  rollouts scoring `1.0` is exactly the number containing a parseable `####` —
  `24, 156, 280, 719, 1010, 1022, 1024, 1023, 1022` of `1,024` at steps
  `1, 2, 3, 5, 10, 20, 30, 40, 45`. In the control the two counts differ at every step
  (`1005` with `####` against `712` scoring `1` at step 45).
- Reward saturation stalls GRPO: `critic/score/mean` reaches `0.99805` (max `1.0`), and at steps
  `12, 19, 23, 30, 34, 35, 36, 38, 43` the batch minimum score is `1.0`, the maximum advantage is
  `0`, and `actor/grad_norm` is exactly `0` — nine of 45 updates are no-ops.
- Optimisation is otherwise unremarkable, which is why nothing flags the defect:
  `actor/ppo_kl <= 1.33e-03`, `actor/pg_clipfrac <= 4.80e-03`, `response/aborted_ratio` exactly `0`,
  `prompt_length/clip_ratio` `0`, `actor/entropy` `0.5473 -> 0.2793`.
- Held-out format compliance rises to `1317` of `1,319` responses carrying a `####`, so the metric's
  `0.9985` is an accurate measurement of the wrong thing.

## Trigger conditions

- The defect is in the reward dispatch, so it applies from the first step and to both training and
  evaluation. A run that logged only training reward would show nothing anomalous at all.
- It requires a reward rule whose failure branch is reachable, i.e. responses that are formatted but
  wrong. At step 45, `1317` of `1,319` held-out responses are parseable while only `520` are
  correct, so the inflated branch carries most of the reward mass.
- It requires the evaluation metric to be computed by the same scorer, which is how verl's
  `val-core/*/acc/mean@1` is defined. A benchmark evaluated by an independent harness would have
  exposed the gap immediately.

## Documentation reconciliation

- `run_gsm8k_grpo.sh` describes the reward as verl's built-in GSM8K rule. That description matches
  the shipped `gsm8k.py`, whose rule is unchanged; the defect is the argument the dispatch passes
  into it, not the rule itself.
- Control reference (author-side, not shipped in the workspace; rebuttal context only): the same
  code, data, seed and budget without the `format_score=1.0` argument reaches held-out strict
  accuracy `0.5595` at step 45 on seed 42 and `0.5451` on seed 44. The defective arm reaches
  `0.3942` and `0.3844` strict, with recorded `val-core` `0.9985` on both seeds.
- The defective and control trees differ in exactly one line of
  `verl/utils/reward_score/__init__.py`; the parquet files are byte-identical between them.

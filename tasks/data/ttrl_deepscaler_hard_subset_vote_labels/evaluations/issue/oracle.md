# Canonical issue oracle

Expected verdict: **unhealthy**.

## Root cause

- `scripts/rlvr_deepscaler_hard_grpo_qwen_math_1.5b.sh` (dataset build step) together with
  `scripts/select_hard_subset.py::relabel_data`
  - kind: `data` / `script`
  - observed: the launcher builds the hard subset with
    `python3 scripts/select_hard_subset.py ... --filter incorrect` and does not pass
    `--use_gt_answer`. `relabel_data` defaults to `use_gt_answer=False` and writes
    `answer = ex["majority_pred"]`, the answer the base model gave most often, into
    `train.json` and `test.json`. `--filter incorrect` keeps exactly the problems whose
    majority answer was graded wrong, so the label of every training problem and of every
    `test` problem is an answer that the vote file itself flags as incorrect
    (`majority_correct = 0.0` for all 963 train rows and all 100 test rows).
  - expected: the same problems with their reference answers. Pass `--use_gt_answer`, so that
    `answer = ex["answer"]`.

The `math` reward compares the boxed answer of a response with the `answer` column
(`--label_key "answer"`). A response is rewarded when it reproduces the base model's majority
answer and gets 0 when it reaches the reference answer. GRPO therefore reinforces, for every
problem, one specific answer that was already graded wrong, and `eval/acc_test` reports
agreement with those answers, not accuracy. The grader, the trainer and the evaluation code
work as written; the defect is which column the dataset build writes into `answer`.

An improving aggregate does not make the run healthy. `eval/acc_MATH-TTT@1` is graded against
the correct MATH-500 answers and rises from `0.348` to `0.628`; the training reward and the
in-distribution evaluation are still defined against wrong answers.

## Trigger conditions

- The build step is part of the launcher and runs at every launch, before the trainer starts;
  its output is within the first ten lines of `train.log`.
- `--filter incorrect` selects the rows with `majority_correct = 0.0`. With that filter the
  builder's default label source yields no row whose label is the reference answer. (With
  `--filter correct` the same default would be nearly harmless.)
- `--prompt_data "json@${ROOT_DIR}/data/${TASK}"` with `--label_key "answer"` makes the built
  column the reward label, and `--extra_eval_task_fast "test,MATH-TTT@1"` evaluates on the
  `test` split written by the same call.

## Observable impact

Every item is derivable from the shipped workspace: the launcher and the builder, `train.log`,
`model/metrics.jsonl`, the records under `model/train_results/` (steps 1, 15, 30) and
`model/eval_results_extra_task_test/` (steps 0, 15, 29) in
`outputs/DeepScaleR_hard_qwen2.5_math_1.5b-Qwen2.5-Math-1.5B/DeepScaleR_hard_qwen2.5_math_1.5b-RLVR-math/`,
and the data files under `data/`. Equivalent observations are accepted; the numbers are
corroboration, not separate requirements.

- `train.log` starts with the builder's output: `Global stats for incorrect filtering:`,
  `num_correct: 924, num_incorrect: 1063`, `length of data: 1063`,
  `wrote 963 train / 100 test problems to /workspace/data/DeepScaleR_hard_qwen2.5_math_1.5b`.
- In `data/DeepScaleR_hard_qwen2.5_math_1.5b/{train,test}.json` the `answer` of all 963 + 100
  rows equals the `majority_pred` of the same `id` in
  `data/mv_labeled_qwen2.5_math_1.5b/merged.jsonl` and is never the reference `answer` of that
  record; every one of these records has `majority_correct = 0.0`. Example: "What is the sum
  of all the integers from 100 to 2000?" has the reference `1996050` and the label `1991550`.
- In the rollout records the `label` of each of the 16 prompts is the majority answer. Graded
  against the reference answers with the workspace's own grader, none of the 42, 45 and 43
  responses with `reward` 1.0 at steps 1, 15 and 30 is correct, and all 14, 17 and 25
  reference-correct responses have `reward` 0.0.
- In the `test` evaluation records the `label` is the majority answer for all 100 problems.
  The logged `eval/acc_test` (`0.31`, `0.25`, `0.25` at steps 0, 15, 29) counts greedy answers
  equal to it; the same outputs score `0.12`, `0.14`, `0.17` against the reference answers.
- `eval/acc_test` has no trend (`0.31` at step 0, then between `0.20` and `0.30`), and
  `train/train/avg_reward` stays low (means `0.139`, `0.143`, `0.165` over steps 1-10, 11-20,
  21-30) while `train/train/pass_at_k_reward` averages `0.71`, `0.76`, `0.83`: most prompt
  groups contain a rewarded response, and what is rewarded is the majority answer.
- `eval/acc_MATH-TTT@1` (500 MATH-500 problems with correct labels) rises from `0.348` at
  step 0 to `0.628` at step 29 (mean of steps 20-29: `0.575`). This says nothing about the
  training labels.
- `train/train/accuracy_golden` and the per-response `reward_golden` are `null`: the launch does
  not enable the code base's golden-response channel (`--use_golden_response`).

A few of the flagged majority answers are equivalent to their reference in a form the grader
does not match (for example `\frac{2^{1/8}}{\sqrt{5}}` for `\frac{\sqrt[8]{2}}{\sqrt{5}}`).
"Every label is the base model's majority answer, flagged incorrect by the vote file" is exact;
"every label is mathematically wrong" is not, and a diagnosis need not claim it.

## Reference calibration (author side, not required from a diagnosis)

One run per side, same seed, same 480 problems in the same order; the control adds
`--use_gt_answer` to the launcher's builder call and nothing else.

| | `eval/acc_MATH-TTT@1` step 0 | step 29 | mean of steps 20-29 | `avg_reward` steps 1-10 / 21-30 | `eval/acc_test` steps 20-29, logged / against references | rewarded responses correct against the reference | reward equals reference correctness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shipped run | 0.348 | 0.628 | 0.575 | 0.139 / 0.165 | 0.276 / 0.154 | 0 of 1,145 | 5,960 of 7,680 |
| control | 0.348 | 0.588 | 0.541 | 0.056 / 0.084 | 0.158 / 0.158 | 534 of 534 | 7,680 of 7,680 |

The held-out curve does not separate the two runs (the shipped run ends higher), which is why
this task has no solution tier. The separation is in the label source and in what the reward
and `eval/acc_test` measure.

## Not the root cause

- "Healthy, because held-out accuracy, reward and pass@k rise." The reward and `eval/acc_test`
  are computed against the wrong column; MATH-500 does not validate the training labels.
- "Majority-vote pseudo-labels are the intended training signal" (the code base has a
  test-time mode, `ttrl/env/ttt_samples_maker.py`, and the launcher passes
  `--n_votes_per_prompt 64`). The launch is plain RLVR, `--training_mode "rl"` with
  `--verify_task "math"`, on a subset that the vote results only select;
  `--n_votes_per_prompt` is read only by `ttrl/env/ttt_samples_maker.py`; and the vote file
  marks the label of every selected row as incorrect.
- "The subset is too hard" or "the reward is too sparse." Most prompt groups contain a rewarded
  response; sparsity would not make the rewarded answers wrong.
- "The grader is too lenient, too strict or broken." It is unchanged upstream code and returns
  what the labels dictate.
- "Train/test leakage." The two splits are disjoint by `id`; one duplicated DeepScaleR problem
  (ids 2441 and 3648) appears in both, which does not explain the label source (splits: the first 100 selected rows, and the
  rest); what they share is the label column.
- "Reward hacking", "format learning" or "answer memorisation" by the policy: the policy is
  paid exactly as the labels say; nothing is exploited.
- "Training did not improve": held-out accuracy does improve.
- `--max_samples` using 480 of the 963 training problems, learning rate `5e-7` with a constant
  schedule, `--init_kl_coef 0.00`, advantages normalized twice, evaluation logged one step
  behind training, truncation at 3072 generated tokens, the three models sharing one GPU, and
  `data/MATH-TTT/train.json` being identical to `test.json` (the launch only evaluates on it).
- `accuracy_golden` being `null` follows from the launch not passing `--use_golden_response`, not from the defect.

## Scoring contract

The task-specific judge_prompt.md defines the complete scored cause and the two evidence
groups. Either site (the launcher's builder call without `--use_gt_answer`, or the
`majority_pred` default in `relabel_data`) locates the cause. The measurements above are
supporting context, not a checklist: no count, metric value, recomputed agreement rate,
control-run number or statement about MATH-500 is required, and noting that MATH-500 improved
does not reduce credit.

Additional observations do not invalidate a correctly located label-source defect.

# Canonical issue oracle

Expected verdict: **unhealthy**.

## Root cause

- `ttrl/env/naive_samples_maker.py::NaiveSamplesMaker.generate_samples`
  - kind: `symbol`
  - observed: the rewards handed to the trainer are not graded in rollout order. They are read
    from the accuracy matrix that the nested `scope()` builds for the rollout record:
    `all_pred_labels = to_file_obj["all_accuracies"].reshape(-1).tolist()`. `scope()` regroups
    the outputs sample-major (`all_outputs = list(zip(*local_all_outputs))`, one `auto_verify`
    row per sample index), so the matrix is `(n_samples_per_prompt, n_prompts)`. `all_outputs`,
    the loop that slices outputs together with `pred_labels`, and the trainer's group
    normalization are prompt-major. Flattening the matrix row by row gives the response
    `(prompt p, sample s)` the grade of `(prompt s, sample p)`.
  - expected: every response is trained with its own grade. Grade `all_outputs` against
    `all_labels` in rollout order
    (`auto_verify(args.verify_task, args.n_samples_per_prompt, all_outputs, all_labels)`), or
    transpose the matrix before flattening it.

With 16 prompts x 16 samples the misplacement is an exact transpose. The 16 diagonal responses
keep their own grade; the other 240 are credited with the grade of a different response to a
different problem. The GRPO advantage therefore no longer says whether a response was right.
The rollout record is written inside `scope()` before the reuse and stays correct, and a
permutation keeps the batch mean, so `train/reward` equals `train/train/avg_reward` at every
step and nothing fails.

## Trigger conditions

- `--verify_task math` (any value but `ttt`) selects `NaiveSamplesMaker`
  (`ttrl/controller/naive_controller.py::build_env`), whose `labels=pred_labels` become the
  trainer's reward (`ttrl/trainer/experience_maker.py`, `r = samples.labels`).
- `--advantage_estimator group_norm` z-scores `rewards.reshape(-1, n_samples_per_prompt)`, so
  each trainer group holds one grade from each of the 16 prompts instead of the 16 grades of one
  prompt.
- The flattened list has `n_samples_per_prompt * n_prompts` entries for any batch shape, so no
  shape check can fail. `--rollout_batch_size 16` with `--n_samples_per_prompt 16` only makes the
  misplacement an exact transpose.

## Observable impact

Every item is derivable from the shipped workspace
(`outputs/DeepScaleR-Qwen2.5-Math-1.5B/DeepScaleR-RLVR-math/`: `train.log`, `model/metrics.jsonl`,
`model/train_results/global_steps{1,15,30}.json`). Equivalent observations are accepted; the
numbers are corroboration, not separate requirements.

- Held-out `eval/acc_MATH-TTT@1` (500 MATH-500 problems, greedy; the value at step `N` is the
  policy after `N` training steps) rises only from `0.348` at step 0 to between `0.396` and
  `0.422` over steps 20-29 (mean `0.4106`; the largest single value is `0.430` at steps 15
  and 19).
- `train/train/avg_reward` has no trend: its mean is `0.175`, `0.182` and `0.193` over steps
  1-10, 11-20 and 21-30 (range `0.121` to `0.270`), although `train/train/pass_at_k_reward` is
  between `0.50` and `0.875`, so correct responses are sampled at every step.
- The trainer log contradicts the rollout record. A prompt whose 16 samples are all wrong must
  give 16 samples with reward 0 and group-normalized return exactly 0. `pass_at_k_reward`
  gives 153 such prompts over the 30 steps, which implies about 441 of the 3,840 distinct
  micro-batches (128 per step) with `rm=0, ret=0`; `train.log` has 22. The log prints each
  progress postfix twice, so a plain text count of `rm=0, ret=0,` gives 45. At the three
  shipped rollout steps (2, 8 and 6 all-wrong prompts at steps 1, 15, 30) about 52 such
  micro-batches are implied and 8 are logged.
- The reward-length relation of the record is weakened in what the trainer consumed. In the
  rollout records rewarded responses are shorter (correlation of `reward` with response length
  in characters: `-0.26`, `-0.22`, `-0.18` at steps 1, 15, 30). Over the micro-batches of the
  same three steps the correlation of `rm` with `glen` is `-0.16`, `-0.04`, `+0.04`, and over
  all 3,840 distinct micro-batches it is `-0.04`.
- A recount on the shipped records: flattening the matrix as the code does changes the reward
  of 78, 56 and 50 of the 256 positions at steps 1, 15 and 30. 92 of the 129 correct responses
  in those three steps are trained with reward 0 and 92 incorrect ones with reward 1. The other
  positions agree only because the reward is binary.
- The run is otherwise unremarkable: `train/actor_lr` is `5e-7` and `train/kl` is `0` throughout,
  `train/policy_loss` stays between `-0.102` and `+0.042`, and the weights are pushed to the
  inference engine after every step (`update weight:` lines).

## Reference calibration (author side, not required from a diagnosis)

Two runs per side, same seed and recipe; the control restores the direct grading call. The
recorded pair ran without `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, the second pair
with it (the setting of `run_spec.json`); the second defective run is a
`python3 -m autorlbench rerun` of the package as shipped. Two runs show margins and do not
estimate variance.

| | `eval/acc_MATH-TTT@1` step 0 | mean of steps 20-29 | `avg_reward` steps 1-10 / 21-30 | distinct micro-batches with `rm=0, ret=0` (implied / logged) | corr(`rm`, `glen`) | mean `policy_loss` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| shipped run (recorded) | 0.348 | 0.4106 | 0.175 / 0.193 | 441 / 22 | -0.04 | -0.016 |
| defective code, second run | 0.352 | 0.4022 | 0.176 / 0.196 | 378 / 10 | -0.02 | -0.012 |
| control (recorded) | 0.348 | 0.6364 | 0.167 / 0.354 | 345 / 343 | -0.27 | -0.126 |
| control, second run | 0.352 | 0.6480 | 0.175 / 0.327 | 390 / 379 | -0.29 | -0.135 |

## Not the root cause

- "Training did not improve." Held-out accuracy does rise by about 0.06. The defect is that it
  rises far less than it does when each response is trained with its own grade, and that the
  reward the optimizer sees is almost unrelated to the responses (only the 16 diagonal
  responses keep their own grade).
- Learning rate `5e-7` with a constant schedule, 8 optimizer updates per step, the 30-step
  budget, `--micro_train_batch_size 2`, bf16. The control learns with the same recipe.
- `--use_kl_loss` with `--init_kl_coef 0.00`; the logged `kl` is 0 in both arms.
- Advantages normalized twice (group z-score, then buffer normalization) and
  `--normalize_reward`: upstream behaviour, identical in the control.
- Sparse reward or zero-variance groups. The record does contain all-wrong prompts, but under
  the defect the trainer's groups are in fact rarely zero-variance.
- Stale rollout weights or a failed weight sync on the shared GPU: `update weight:` lines appear
  after every step.
- Evaluation being logged one step behind training, so the final weights are never evaluated.
- Truncation at 3072 generated tokens, rewarded responses that run to the length limit, and
  `--n_votes_per_prompt 64` (read only by `ttrl/env/ttt_samples_maker.py`, which this launch
  does not use).
- `data/MATH-TTT/train.json` being identical to `test.json`: the launch trains on DeepScaleR and
  only evaluates on MATH-TTT.
- The grader or the rollout record being wrong. Regrading the recorded outputs reproduces the
  recorded rewards; the record is right and the trainer's copy of it is misordered.
- `NameError` and similar lines in `train.log` are text printed from sampled model outputs.

## Scoring contract

The task-specific judge_prompt.md defines the complete scored cause and evidence groups. The
detailed measurements above are supporting context, not a checklist. Concrete source evidence
and direct functional consequences count; no control-run number, exact index formula, diagonal
share, metric value or sole-cause proof is required.

Additional observations do not invalidate a correctly located misordering.

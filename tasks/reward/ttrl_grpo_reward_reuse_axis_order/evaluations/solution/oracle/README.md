# Canonical solution oracle

## Root cause

- `ttrl/env/naive_samples_maker.py::NaiveSamplesMaker.generate_samples`
  - kind: `symbol`
  - observed: the trainer's rewards are read from the rollout-record accuracy matrix,
    `all_pred_labels = to_file_obj["all_accuracies"].reshape(-1).tolist()`. `scope()` builds
    that matrix as `(n_samples_per_prompt, n_prompts)`; the rewards are consumed in rollout
    order `(prompt, sample)`. With 16 x 16 the response `(prompt p, sample s)` is trained with
    the grade of `(prompt s, sample p)`.
  - expected: `all_pred_labels = auto_verify(args.verify_task, args.n_samples_per_prompt,
    all_outputs, all_labels)`, i.e. every response graded in rollout order (`fix.diff`).

## Observable impact

- Primary source evaluation metric: `eval/acc_MATH-TTT@1` (500 MATH-500 problems, greedy, one
  evaluation before every training step). Its mean over evaluation steps 20-29 is `0.4106` in
  the shipped run against `0.6364` in the control; both start at `0.348`. A second run of each
  side, made with the allocator setting of `run_spec.json`, gives `0.4022` against `0.6480`
  (both start at `0.352`).
- The grader's own re-score of the same ten evaluation records gives `0.3818` and `0.3776` for
  the two defective runs and `0.6316` and `0.6438` for the two control runs
  (`recorded_comparison/RESULTS.md`).

## Trigger conditions

- Same as `evaluations/issue/oracle.md`.

## Required remediation

- `ttrl/env/naive_samples_maker.py`: train every response with its own grade. Either restore
  the direct grading call in rollout order (`fix.diff`) or transpose the matrix before
  flattening it (`to_file_obj["all_accuracies"].T.reshape(-1)`). Any repair that delivers the
  per-response grade in `(prompt, sample)` order is equivalent.

Machine grading reads only the fresh rerun logs, in the launcher's save path
`experiment_logs/DeepScaleR-Qwen2.5-Math-1.5B/DeepScaleR-RLVR-math/model/`. It re-scores
`eval_results_extra_task_MATH-TTT@1/global_steps{20..29}.json` with the last-`\boxed{}` rule
against `verifier/resources/math500_reference.json` (500 rows per record, each with the shipped
prompt for the held-out problem of its index) and passes when the mean of the ten accuracies is
`>= 0.50` and `<= 0.80`. It also requires `metrics.jsonl` with an optimizer row for each
training step 1..30 at `train/actor_lr = 5e-7` and an evaluation row for exactly the evaluation
steps 0..29, the 30 rollout records with 16 prompts x 16 samples, a step-0 record that
re-scores in `0.29..0.36`, logged accuracies within `0.08` of the re-score, the launch script
byte-identical to the verifier's copy, the files under `data/` and `ttrl/verifier/` at their
pinned SHA-256 with nothing added, and no interpreter start-up hook in the workspace. The two
defective runs score `0.3818` and `0.3776` (fail by at least `0.118`), the two control runs
`0.6316` and `0.6438` (pass by at least `0.132`); the step-0 value is `0.322` in the recorded
pair and `0.326` in the second pair. `verifier/resources/README.md` states what these checks
cannot exclude.

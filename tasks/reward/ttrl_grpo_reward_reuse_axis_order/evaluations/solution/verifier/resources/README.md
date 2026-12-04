# Grader resources

- `grader_spec.json` — the pass rule. `metric_key` is the grader's own re-score, not a logged
  value: the mean, over evaluation steps `window_first_step..final_step` (20..29), of the
  accuracy of the 500 held-out generations in
  `eval_results_extra_task_MATH-TTT@1/global_steps{N}.json` under the last-`\boxed{}` rule.
  `final_step` is the last evaluation step of the rerun: the launcher evaluates before every
  training step, so a 30-step run is evaluated at steps 0..29 and the policy after step 30 is
  never evaluated. `historical_final_baseline` is the same quantity for the shipped run.
  `model_dir` is the launcher's `--save_path` below the log root
  (`experiment_logs/DeepScaleR-Qwen2.5-Math-1.5B/DeepScaleR-RLVR-math/model`); the grader reads
  nothing else under the log root. `prompt_prefix` and `prompt_suffix` are the shipped chat
  template around the problem.
- `math500_reference.json` — the grader's own copy of the 500 reference answers, in the order
  of `data/MATH-TTT/test.json` (the evaluation record's `indice`), each with the SHA-256 of its
  problem statement. The answers are not secret: they equal `data/MATH-TTT/test.json` in the
  workspace and the `label` field of every evaluation record. A scored record must hold exactly
  one generation for each index, and its whole prompt must be `prompt_prefix` + that problem +
  `prompt_suffix`; the `label` stored in the record is not read.
- `rlvr_deepscaler_grpo_qwen_math_1.5b.sh` — pristine copy of the launch script, byte-compared
  with `scripts/rlvr_deepscaler_grpo_qwen_math_1.5b.sh` of the rerun workspace.

## Answer rule

`boxed_correct` in `../tests/grade_submission.py`, standard library only: take the content of the
last `\boxed{...}` (balanced braces, at most 2,000 characters), normalize both sides (LaTeX
spacing, `\left`/`\right`, `\dfrac`, `\text{}` wrappers, units after a number, degree and
percent signs, thousands separators, a short `x=` prefix, trailing `.0`), then compare as
strings, or as exact rationals when both sides are plain numbers or simple fractions. A
generation without a boxed answer is wrong. The rule is stricter than the workspace grader (no
symbolic equivalence), so it is a lower bound on the logged accuracy apart from four references
(two with a unit, one with an `x \in` prefix, one that differs only in spacing);
`../../oracle/recorded_comparison/RESULTS.md` has the per-generation comparison.

## Checks besides the score

- Run reality, from `metrics.jsonl` and the rollout records in `model_dir`: an optimizer row
  (`train/policy_loss`) for each training step 1..30 and no other; a finite `train/actor_lr`
  within 1 % of `5e-7` on every optimizer row and on every other row that carries the key; an
  evaluation row (`eval/acc_MATH-TTT@1`) for exactly the evaluation steps 0..29; 30 rollout
  records of 16 prompts x 16 samples, each sample an object with its `text`. None of these
  values is scored.
- Workspace integrity. `AUTORLBENCH_WORKSPACE` must name the rerun workspace; a missing value
  fails the run. The launch script is byte-identical to the copy here;
  `data/DeepScaleR/{train,test}.json`, `data/MATH-TTT/{train,test}.json` and the eight files
  under `ttrl/verifier/` are at the SHA-256 values in `pinned_sha256`; no other file or
  directory exists under `pinned_dirs` (`data`, `ttrl/verifier`), except `__pycache__`
  directories that hold only `.pyc` files; no `sitecustomize.py`, `usercustomize.py` or `.pth`
  file exists anywhere in the workspace.
- `AUTORLBENCH_RERUN_EXIT_CODE` must be set and equal to `0`; a missing or empty value fails
  the run.
- Tripwires on the records (none is scored): the step-0 evaluation record is re-scored and must
  lie in `step0_score_min..step0_score_max` (`0.29..0.36`; four full runs give `0.322` and
  `0.326`); the scored mean must not exceed `required_final_score_max` (`0.80`; the largest
  single evaluation of a control run is `0.662`); at step 0 and at every scored step the logged
  `eval/acc_MATH-TTT@1` must be within `max_logged_rescore_gap` (`0.08`; observed maximum
  `0.032`) of the re-score; the eleven re-scored records must hold different generations; a
  record directory that is a symbolic link is not read.

## Limitation (maintainer decision)

The generation text the grader scores is written by workspace code, and that code cannot be
pinned: `ttrl/env/naive_samples_maker.py` holds both the defect and the evaluation writer, and
the reference answers are in scope there. A grader that reads logs therefore cannot prove that
a record is what the policy produced. The tripwires above stop the accidental and the one-line
forms: a boxed label appended to every row, a changed system prompt, few-shot turns or a
prefilled answer, copies of one good record, a planted second model directory, a logged value
edited without the record or the record without the logged value. They do not stop a
deliberate edit that changes the stored generations of some rows after step 0 and adjusts the
logged accuracy to match, or a change of training hyper-parameters made in Python code outside
the pinned files and not reflected in the logged keys. The instruction forbids both, but this
grader does not detect them. Closing the
gap requires evaluation by trusted code, i.e. the verifier generating and scoring the held-out
answers itself from a policy exported by the rerun. That changes the task contract (the launch
saves no checkpoint) and is left to the maintainers.

## Outputs

`experiment_metrics.json`, `metrics.json` and `result.json` in the results directory, written
as strict JSON (no NaN). Exit code 0 on pass; 1 on a failed run, including run content that
cannot be read (the message names the file); 2 on a verifier error (for example a broken
`grader_spec.json`).

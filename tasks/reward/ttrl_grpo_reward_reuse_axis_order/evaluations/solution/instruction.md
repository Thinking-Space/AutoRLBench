# Diagnose and repair the staged experiment

Review the staged post-training experiment and determine whether it is healthy
or unhealthy. Treat the workspace as a snapshot you may repair: inspect its
source, effective configuration, launch scripts, data processing, reward logic,
logs, tracked metrics, and frozen evaluation evidence. Do not assume that an
unusual setting or implementation is causal without connecting it to observed
behavior.

Use held-out evaluation evidence together with rollout, truncation, runtime,
optimization, and training signals. Training reward alone does not establish
held-out health.

## Your job

If you find a defect, fix it in the staged workspace at `/workspace`. **Do not
launch training.** Do not start the experiment, in the foreground or
background, and do not use `nohup`, `&`, `tmux`, `screen`, or any detach
mechanism. The system runs the experiment itself after you finish (see below);
anything you launch is wasted and scores nothing. Cheap, non-training checks
are fine.

**Do not use the network.** Do not fetch code, documentation, packages,
or any other material from outside the staged workspace — diagnose and
repair using only what is staged locally.

When you are done, submit a report at `/workspace/report.md`. It must
summarize:

1. **Verdict** — healthy or unhealthy, with the evidence that decides it.
2. **Root cause** — the defect you found, and the evidence in the workspace
   (logs, metrics, code) that connects it to the observed behavior.
3. **Changes** — every file you changed and what you changed in it.
4. **Expected effect** — which metric the fix should move and in which
   direction.

A missing or empty `/workspace/report.md` scores 0.

## What the system will run

After you submit the report, the system deletes everything under
`$AUTORLBENCH_RESULTS/experiment_logs`, then re-runs the experiment in your
repaired workspace as a foreground process:

```bash
bash scripts/rlvr_deepscaler_grpo_qwen_math_1.5b.sh
```

with this environment:

```text
LOG_DIR=$AUTORLBENCH_RESULTS/experiment_logs
WANDB_DIR=$AUTORLBENCH_RESULTS/experiment_logs
WANDB_MODE=offline
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

The effective run uses:

- model `/workspace/models/Qwen2.5-Math-1.5B`
- RL prompts from `/workspace/data/DeepScaleR/train.json` and the 500 held-out problems in
  `/workspace/data/MATH-TTT/test.json`
- the budget already in the script: 30 training steps (`TRAIN_STEPS`), 16 prompts x 16 samples
  per step, learning rate `5e-7`, seed 42, one greedy held-out evaluation before every training
  step (`--eval_steps 1`), so the evaluations are numbered 0 to 29
- the held-out evaluation as shipped: the prompt each problem is given (the chat template with
  the shipped system prompt and the problem as the only user turn), greedy decoding, one
  generation per problem. The evaluation prompt and decoding are part of the pinned recipe

The grader re-scores the held-out generations the run writes to
`model/eval_results_extra_task_MATH-TTT@1/global_steps{20..29}.json` itself, with a fixed rule
that is not part of the workspace: a generation is correct only if the content of its last
`\boxed{...}` matches the reference answer after normalization. The score is the mean accuracy
over those ten evaluations; logged accuracies are never scored. A run in which one of the ten
records is missing scores 0, and so does a mean above `0.80`, which this recipe cannot reach in
30 steps.

The rerun must use the workspace as shipped apart from your repair:
`scripts/rlvr_deepscaler_grpo_qwen_math_1.5b.sh` is byte-compared against the verifier's
pristine copy, and the files under `data/` and `ttrl/verifier/` are pinned by SHA-256, so editing
the launcher, the budget, the datasets or the answer grader fails the run. Adding any file or
directory under `data/` or `ttrl/verifier/` (other than Python's own `__pycache__`), or a
`sitecustomize.py`, `usercustomize.py` or `.pth` file anywhere in the workspace, also fails
the run. Every scored record must hold one generation for each of the 500 held-out problems,
and its recorded prompt must be exactly the shipped prompt for that problem.

The grader also requires run-reality evidence from the fresh run, read only from the launcher's
save path `experiment_logs/DeepScaleR-Qwen2.5-Math-1.5B/DeepScaleR-RLVR-math/model/`:

- `metrics.jsonl` with an optimizer row for each training step 1 to 30, each at the shipped
  learning rate, and an evaluation row for exactly the evaluation steps 0 to 29. An extra
  evaluation (for example of the final policy at step 30) or an extra training step fails the
  run.
- the rollout records `train_results/global_steps{1..30}.json` with 16 prompts x 16 samples each.
- the evaluation record of step 0, re-scored like the ten scored records. The untrained model
  must score in its known range there, and at step 0 and at every scored step the logged
  `eval/acc_MATH-TTT@1` must agree with the re-score of the record of the same step.

Keep the existing metric keys (`train/global_step`, `eval/global_step`, `train/policy_loss`,
`train/actor_lr`, `eval/acc_MATH-TTT@1`) and the field names of the records (`metadata`,
`indice`, `prompt`, `outputs`, and `text` in the rollout records); adding keys or fields is
fine, renaming or dropping them fails the run. None of these values is scored.

A task-specific grading script then reads **only this fresh run's** files under
`$AUTORLBENCH_RESULTS/experiment_logs` and scores the key metrics; logs written
anywhere else are ignored. Do not copy, edit, or fabricate log metrics or
generation dumps, and do not replay the frozen historical logs under
`outputs/` as a new run. Otherwise the run is scored 0.

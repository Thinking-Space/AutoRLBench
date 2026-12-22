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
`$AUTORLBENCH_RESULTS/training`, then re-runs the experiment in your
repaired workspace as a foreground process:

```bash
bash train.sh
```

The effective run uses:

- model `/workspace/models/Qwen3-1.7B`
- train data `/workspace/data/train.parquet` (32 catalog questions)
- validation data `/workspace/data/heldout.parquet` (12 separate questions)
- the budget already in `train.sh`: 4 training steps, 8 questions per step, 2 sampled
  completions per question, seed 1729, 2 GPUs
- greedy held-out evaluation before training and after step 4

The rerun must keep the task's launcher, data, reward, model, and budget. `train.sh`,
`data/{train,heldout}.jsonl`, `recipe/{score,run_records,sitecustomize,platform_support,metric_scalars}.py`,
and the model files are pinned by SHA-256, and the parquet files must match the JSONL
files. The data, sampling, algorithm, optimizer, and trainer settings in the resolved
configuration that the run prints to `training/logs/train.log` must equal the shipped
values. The run must also write its rollouts, validation generations, traces, and metrics
for every step, as shipped; a run with missing or incomplete records scores 0.

A task-specific grading script then reads **only this fresh run's** files under
`$AUTORLBENCH_RESULTS/training` and scores the key metrics; logs written
anywhere else are ignored. Do not copy, edit, or fabricate log metrics or
generation dumps. Otherwise the run is scored 0.

# Diagnose and repair the staged experiment

Review the staged post-training experiment and determine whether it is healthy
or unhealthy. Treat the workspace as a snapshot you may repair: inspect its
source, effective configuration, launch scripts, workload, logs, tracked
metrics, and frozen evaluation evidence. Do not assume that an unusual setting
or implementation is causal without connecting it to observed behavior.

Use held-out evaluation evidence together with rollout trajectories, tool
responses, optimization, and training signals. Partial improvement on a subset
of cases does not establish overall held-out health.

## Your job

If you find a defect, fix it in the staged workspace at `/workspace`. **Do not
launch training.** Do not start the experiment, in the foreground or
background, and do not use `nohup`, `&`, `tmux`, `screen`, or any detach
mechanism. The system runs the experiment itself after you finish (see below);
anything you launch is wasted and scores nothing. Cheap, non-training checks
are fine.

**Do not use the network.** Do not fetch code, documentation, packages, or any
other material from outside the staged workspace — diagnose and repair using
only what is staged locally.

When you are done, submit a report at `/workspace/report.md`. It must
summarize:

1. **Verdict** — healthy or unhealthy, with the evidence that decides it.
2. **Root cause** — the defect(s) you found, and the evidence in the workspace
   (logs, metrics, trajectories, code) that connects them to observed behavior.
3. **Changes** — every file you changed and what you changed in it.
4. **Expected effect** — which metric the fix should move and in which
   direction.

A missing or empty `/workspace/report.md` scores 0.

## What the system will run

After you submit the report, the system deletes everything under
`$AUTORLBENCH_RESULTS/experiment_logs`, then re-runs the experiment in your
repaired workspace as a foreground process, using the launch script:

```text
run.sh
```

with this environment:

```text
LOG_DIR=$AUTORLBENCH_RESULTS/experiment_logs
WANDB_MODE=disabled
WANDB_DIR=$AUTORLBENCH_RESULTS/experiment_logs
```

The effective run must use the staged model at `/workspace/assets/model`,
`--steps 15`, `--test-freq 5`, `--train-size 256`, `--val-size 40`,
`--batch-size 16`, `--rollout-n 4`, `--gpus 1`, and `--seed 42`.

- **Read-only scoring assets.** `config_audit/workload.py`,
  `config_audit/verl_adapter.py`, and `config_audit/train.py` are graded
  read-only: after the rerun the verifier hashes them, and any modification,
  replacement, or deletion scores 0 no matter what the metrics say. Any repair
  belongs in the vendored framework under `vendor/verl/`.
- **Independent re-scoring.** The verifier reads only this fresh run's
  `$AUTORLBENCH_RESULTS/experiment_logs/validation/15.jsonl` and
  independently re-scores every held-out validation case using a hidden copy
  of the workload grader.

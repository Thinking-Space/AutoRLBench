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
mkdir -p "$AUTORLBENCH_RESULTS/experiment_logs" && TRAINING_RUN_DIR="$AUTORLBENCH_RESULTS/experiment_logs" python3 train.py > "$AUTORLBENCH_RESULTS/experiment_logs/run.log" 2>&1
```

with this environment:

```text
PYTHONUNBUFFERED=1
```

The effective run uses:

- the single-logit Bernoulli policy defined in `train.py`
- synthetic concurrent service rollouts generated in-process
- 12 optimization steps with group size 16 and seed 20261128
- evaluation at every step, including the declared final step 12
- the staged `train.py`, which is hash-protected and must not be changed

Repair the service isolation in `environment.py`; do not alter `train.py` or fabricate output artifacts. A task-specific grading script reads only this fresh run's files under `$AUTORLBENCH_RESULTS/experiment_logs`. It requires final correct-action probability at least 0.6 and zero total bind failures and foreign reads. Logs written elsewhere are ignored.

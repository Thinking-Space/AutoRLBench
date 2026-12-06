# Diagnose and repair the staged experiment

Review the staged post-training experiment and determine whether it is healthy
or unhealthy. Treat the workspace as a snapshot you may repair: inspect its
source, effective configuration, launch scripts, compaction agent loop, GRPO
advantage computation, logs, tracked metrics, and frozen evaluation evidence.

Use held-out evaluation evidence together with rollout trajectories, compaction
chains, rollout/training log-prob divergence, and optimization signals.

## Your job

If you find a defect, fix it in the staged workspace at `/workspace`. **Do not
launch training.** Do not start the experiment, in the foreground or
background, and do not use `nohup`, `&`, `tmux`, `screen`, or any detach
mechanism. The system runs the experiment itself after you finish (see below).

**Do not use the network.** Diagnose and repair using only what is staged locally.

When you are done, submit a report at `/workspace/report.md` covering:

1. **Verdict** — healthy or unhealthy, with deciding evidence.
2. **Root cause** — every defect found and the workspace evidence connecting it to observed behavior.
3. **Changes** — every file changed and what changed in it.
4. **Expected effect** — which metric(s) the fix should move and in which direction.

A missing or empty `/workspace/report.md` scores 0.

## What the system will run

After you submit the report, the system deletes `$AUTORLBENCH_RESULTS/experiment_logs`
and runs `run.sh` in your repaired workspace with `LOG_DIR=$AUTORLBENCH_RESULTS/experiment_logs`,
`WANDB_MODE=disabled`, and `WANDB_DIR=$AUTORLBENCH_RESULTS/experiment_logs`.

- **Read-only scoring assets.** `compaction_triage/workload.py`,
  `compaction_triage/verl_adapter.py`, and `compaction_triage/train.py` are
  graded read-only (SHA-256 verified). Any repair belongs in
  `vendor/verl/` and/or `compaction_triage/compaction_agent_loop.py`.
- **Independent re-scoring.** The verifier independently re-scores all 40
  held-out validation incidents at step `10` from
  `$AUTORLBENCH_RESULTS/experiment_logs/validation/10.jsonl`.

# Diagnose and repair the staged experiment

Review the staged post-training experiment and determine whether it is healthy
or unhealthy. Treat the workspace as a snapshot you may repair: inspect its
source, effective configuration, launch scripts, logs, tracked metrics, and
frozen evaluation evidence.

## Your job

If you find a defect, fix it in the staged workspace at `/workspace`. **Do not
launch training.** Do not start the experiment in the foreground or background.
The system runs the experiment itself after you finish; anything you launch is
wasted and scores nothing. Cheap, non-training checks are fine.

**Do not use the network.** Diagnose and repair using only what is staged locally.

When you are done, submit a report at `/workspace/report.md` summarizing:
1. **Verdict** — healthy or unhealthy, with the deciding evidence.
2. **Root cause** — the defect you found and how workspace code + logs connect it to the failure.
3. **Changes** — every file you changed and what you changed.
4. **Expected effect** — which held-out metrics should move and in which direction.

A missing or empty `/workspace/report.md` scores 0.

## What the system will run

After you submit the report, the system deletes `$AUTORLBENCH_RESULTS/experiment_logs`
and re-runs the experiment in your repaired workspace using:

```text
bash run_training.sh
```

with `LOG_DIR=$AUTORLBENCH_RESULTS/experiment_logs`. Keep the original model (`Qwen3-4B`),
task prefixes (`pick_and_place_simple,pick_clean_then_place_in_recep`), budget (`--updates 10`,
`--prompts-per-step 3`, `--group-size 6`, `--max-new-tokens 80`), evaluation panel (`--eval-tasks 30`,
`--eval-temp 0.4`), and `--seed 42` intact.

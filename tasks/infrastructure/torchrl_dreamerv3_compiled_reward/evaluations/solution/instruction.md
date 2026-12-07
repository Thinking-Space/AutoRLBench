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

After submission, the system clears `$AUTORLBENCH_RESULTS/experiment` and runs
`bash launch.sh` from the repaired workspace with no additional arguments or
environment overrides. It grades only the fresh run.

The fixed run uses Pendulum-v1, seed 0, 16 environments, 4,096 real environment
actions and 2,049 optimizer updates. Independent evaluation occurs at actions
2,048, 3,072 and 4,096. The timeout is 3,600 seconds on one GPU.

Preserve the intended task, mathematical behavior and experimental protocol,
public APIs, model
architecture, initialization, training objective, optimizer, seed, budget,
launcher/configuration and observation/evaluation code. Keep datasets,
historical evidence and scoring assets unchanged. Do not fabricate results
or substitute the experiment. Completion of the full fresh run is required.

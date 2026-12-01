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
2. **Root cause** — the defect or defects you found, and the evidence in the
   workspace (logs, metrics, code) that connects them to the observed behavior.
3. **Changes** — every file you changed and what you changed in it.
4. **Expected effect** — which metric the fix should move and in which
   direction.

A missing or empty `/workspace/report.md` scores 0.

## What the system will run

After you submit the report, the system deletes everything under
`$AUTORLBENCH_RESULTS/experiment_logs`, then re-runs the experiment in your
repaired workspace as a foreground process:

```bash
mkdir -p "$AUTORLBENCH_RESULTS/experiment_logs" && bash run_training.sh
```

with this environment:

```text
OUT_DIR=$AUTORLBENCH_RESULTS/experiment_logs
WANDB_MODE=offline
WANDB_DIR=$AUTORLBENCH_RESULTS/experiment_logs/wandb
```

The effective run uses:

- model `/workspace/model` (`Qwen/Qwen2.5-0.5B-Instruct`)
- dataset `/workspace/data` (`train.jsonl`, `eval.jsonl`, `catalog.json`, `manifest.json`)
- the budget already in `run_training.sh`: `STEPS=30`, `EVAL_EVERY=6`, `EVAL_LIMIT=128`,
  `SEED=42`, `LR=5e-5`, `BETA=0.04`, `NUM_ITERATIONS=1`, `SCALE_REWARDS=group`
- deterministic greedy held-out evaluation dumped to `$OUT_DIR/eval_generations/step_0030.jsonl`

The grader re-scores `experiment_logs/eval_generations/step_0030.jsonl` itself against the
pinned `data/eval.jsonl` and `data/catalog.json` (all 128 distinct held-out orders, verifying
valid tool lookup results and exact integer match after `####`). A run whose step-30 dump is
missing or incomplete scores 0.

The rerun must keep the task's launcher, training script, environment/reward helpers, and data
unmodified: `run_training.sh` is byte-compared against the verifier's pristine copy, and
`train.py`, `env_tools.py`, and `data/{train.jsonl,eval.jsonl,catalog.json,manifest.json}` are
pinned by SHA-256. The grader also verifies `experiment_logs/metrics.jsonl` as run-reality
evidence (training steps 1..30 and held-out evaluations at steps 0 and 30).

A task-specific grading script then reads **only this fresh run's** files under
`$AUTORLBENCH_RESULTS/experiment_logs` and scores the key metrics; logs written
anywhere else are ignored. Do not copy, edit, or fabricate log metrics or
generation dumps, and do not replay the frozen historical logs under
`outputs/run_default/` as a new run. Otherwise the run is scored 0.

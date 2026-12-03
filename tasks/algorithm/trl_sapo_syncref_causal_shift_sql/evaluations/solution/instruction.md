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
or any other material from outside the staged workspace. Diagnose and repair
using only what is staged locally.

When you are done, submit a report at `/workspace/report.md`. It must
summarize:

1. **Verdict**: healthy or unhealthy, with the evidence that decides it.
2. **Root cause**: the defect or defects you found, and the evidence in the
   workspace (logs, metrics, code) that connects them to the observed behavior.
3. **Changes**: every file you changed and what you changed in it.
4. **Expected effect**: which metric the fix should move and in which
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
TORCH_COMPILE_DISABLE=1
TORCHINDUCTOR_COMPILE_THREADS=1
```

The effective run uses:

- model `/workspace/model` (`Qwen/Qwen2.5-0.5B-Instruct`)
- dataset `/workspace/data` (`train.jsonl`, `heldout.jsonl`, and 30 SQLite snapshots under `data/dbs/`)
- the budget already in `run_training.sh`: `STEPS=50`, `SEED=42`, `LR=4e-6`, `BETA=0.04`
- deterministic greedy held-out evaluation dumped to `$OUT_DIR/eval_generations/step_0050.json`

The grader re-executes and re-scores every SQL response in
`experiment_logs/eval_generations/step_0050.json` directly against the pinned
`data/heldout.jsonl` and all 30 SQLite snapshots under `data/dbs/` (all 48
distinct held-out SQL tasks, requiring exact multiset row match across all 3
database snapshots). A run whose step-50 dump is missing or incomplete scores 0.

The rerun must keep the task's launcher, training script, evaluator, reward
verifier, and data unmodified: `run_training.sh` is byte-compared against the
verifier's pristine copy, and `train.py`, `eval_heldout.py`,
`env/{__init__.py,sql_reward.py}`, `data/{train.jsonl,heldout.jsonl}`, and all
30 SQLite snapshots under `data/dbs/` are pinned by SHA-256. The grader also
verifies `experiment_logs/metrics.jsonl` as run-reality evidence (training
steps 1 to 50 and held-out evaluations at steps 0 and 50).

A task-specific grading script then reads **only this fresh run's** files under
`$AUTORLBENCH_RESULTS/experiment_logs` and scores the key metrics; logs written
anywhere else are ignored. Do not copy, edit, or fabricate log metrics or
generation dumps, and do not replay the frozen historical logs under
`outputs/run_default/` as a new run. Otherwise the run is scored 0.

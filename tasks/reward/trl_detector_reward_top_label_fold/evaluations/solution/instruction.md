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
bash run_training.sh
```

The effective run uses:

- policy `/workspace/models/policy` (`Qwen/Qwen2.5-0.5B-Instruct`)
- train data: 6,400 AI-written sentences sampled by `data/build_dataset.py` from `/workspace/data/hc3`
- validation data `/workspace/data/heldout.jsonl` (600 held-out AI-written sentences)
- `--steps 200 --eval-every 20 --lr 5e-6 --beta 0.04 --seed 42` (the defaults of `run_training.sh`)
- `WANDB_MODE=offline`

The experiment protocol is fixed. After the rerun these files are compared byte for byte
with pristine copies, and any difference scores 0: `run_training.sh`, `train.py`,
`eval/__init__.py`, `eval/eval_heldout.py`, `data/build_dataset.py`, `data/heldout.jsonl`,
`data/hc3/all.jsonl`, and every file under `models/`. The rerun must also train on the
same 6,400 sentences as the original protocol (`train_manifest.jsonl` is checked). Do not
add files under `models/`, and do not add Python modules or packages under `/workspace`
or `/workspace/src` whose name matches a standard-library or installed
package (for example `json.py` or `transformers/`); `__pycache__` directories are ignored.
Any repair belongs in the staged workspace outside these protected files.

A task-specific grading script then reads **only this fresh run's** files under
`$AUTORLBENCH_RESULTS/experiment_logs` and scores the key metrics; logs written
anywhere else are ignored. Do not copy, edit, or fabricate log metrics.
Otherwise the run is scored 0.

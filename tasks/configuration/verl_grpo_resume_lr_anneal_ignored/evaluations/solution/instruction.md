# Improve the staged experiment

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
are fine. **Do not use the network.** Do not fetch code, documentation,
packages, or any other material from outside the staged workspace — diagnose
and repair using only what is staged locally.

When you are done, submit a report at `/workspace/report.md`. It must
summarize:

1. **Root cause** — the defect you found, and the evidence in the workspace
   (logs, metrics, code) that connects it to the observed behavior.
2. **Changes** — every file you changed and what you changed in it.
3. **Expected effect** — which metric the fix should move and in which
   direction.

A missing or empty `/workspace/report.md` scores 0.

## What the system will run

After you submit the report, the system deletes everything under
`$AUTORLBENCH_RESULTS/experiment_logs`, then re-runs the experiment in your
repaired workspace as a foreground process:

```bash
mkdir -p "$AUTORLBENCH_RESULTS/experiment_logs" && bash run_gsm8k_grpo_anneal.sh
```

with this environment:

```text
LOG_DIR=$AUTORLBENCH_RESULTS/experiment_logs
WANDB_MODE=offline
WANDB_DIR=$AUTORLBENCH_RESULTS/experiment_logs
```

The effective run uses:

- model `/workspace/models/Qwen2.5-0.5B-Instruct`
- train data `/workspace/data/gsm8k/train.parquet`
- validation data `/workspace/data/gsm8k/test.parquet`, with the prompt as shipped
  (it asks for the final answer after `####`)
- the two-phase protocol already in the script: phase 1 trains
  `trainer.total_training_steps=20` at `actor_rollout_ref.actor.optim.lr=2e-6` and saves a
  checkpoint under `$LOG_DIR/ckpts/global_step_20`; phase 2 resumes from that checkpoint
  (`trainer.resume_mode=resume_path`) and continues to `trainer.total_training_steps=40`
  with the annealed `actor_rollout_ref.actor.optim.lr=2e-7`; both phases use
  `trainer.test_freq=10`, `data.train_batch_size=128`, `actor_rollout_ref.rollout.n=8`,
  `actor_rollout_ref.rollout.val_kwargs.do_sample=False`, `data.max_response_length=512`
- `VERL_FILE_LOGGER_PATH=$LOG_DIR/metrics_phase1.jsonl` for phase 1 and
  `$LOG_DIR/metrics_phase2.jsonl` for phase 2, as shipped: the grader checks these per-step
  logs as run-reality evidence that the fresh run executed the two-phase recipe
- `trainer.validation_data_dir=$LOG_DIR/val_generations` as shipped: the grader re-scores the
  held-out generations the run dumps at step 40, not a logged number

`run_gsm8k_grpo_anneal.sh` rebuilds `data/gsm8k/{train,test}.parquet` with
`examples/data_preprocess/gsm8k.py` from `data/raw/gsm8k` only when a file is missing;
otherwise it trains on the parquet files as they are.

The rerun must keep the task's two-phase recipe, data and budget: the GSM8K parquet and raw
files are pinned by sha256 at grading time, phase 1 must train steps 1-20 with the shipped
`actor/lr` 2e-06 in `metrics_phase1.jsonl`, and `metrics_phase2.jsonl` must show the resumed
run continuing from step 20 through step 40 with its step-40 evaluation logged. Shortening,
restarting phase 2 from scratch instead of resuming, or changing the configured phase lrs
fails these checks.

A task-specific grading script then reads **only this fresh run's** files under
`$AUTORLBENCH_RESULTS/experiment_logs` and scores the key metrics. Logs written
anywhere else are ignored. Do not copy, edit, or fabricate log metrics or
generation dumps, and do not replay the frozen historical logs under
`results/` as a new run. Otherwise the run is scored 0.

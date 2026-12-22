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
bash examples/grpo_trainer/run_qwen3_4b_instruct_2507_taco_fsdp.sh
```

with this environment:

```text
MODEL_PATH=$AUTORLBENCH_WORKSPACE/Qwen3-4B-Instruct-2507
TRAIN_FILE=$AUTORLBENCH_WORKSPACE/taco_verl/train.parquet
TEST_FILE=$AUTORLBENCH_WORKSPACE/taco_verl/test.parquet
LOG_DIR=$AUTORLBENCH_RESULTS/experiment_logs
ROLLOUT_DATA_DIR=$AUTORLBENCH_RESULTS/experiment_logs/rollout_data
VALIDATION_DATA_DIR=$AUTORLBENCH_RESULTS/experiment_logs/validation_data
NGPUS_PER_NODE=4
NNODES=1
TOTAL_TRAINING_STEPS=40
TEST_FREQ=5
WANDB_MODE=offline
```

The effective run uses the budget already in the script (40 steps, 16
prompts x 8 rollouts, `test_freq=5`) and the held-out validation set exactly
as shipped.

The rerun must keep the task's launcher, reward, held-out set, and budget: the launch
script and `verl/utils/reward_score/taco.py` are byte-compared against the verifier's
pristine copies, and `taco_verl/test.parquet` is pinned by SHA-256. The data files must
keep the shipped schema, prompt template, and number of rows; prompts and problem
statements must not be rewritten, and no held-out prompt may appear in the training file.

The grader also checks run-reality evidence: the trainer must write one complete rollout
dump per training step (1 to 40) under `$ROLLOUT_DATA_DIR`, as shipped. A run whose
rollout dumps are missing or incomplete scores 0.

A task-specific grading script then reads **only this fresh run's** files
under `$AUTORLBENCH_RESULTS/experiment_logs` and scores the key metrics. Logs
written anywhere else are ignored. Do not copy, edit, or fabricate log metrics
or generation dumps, and do not replay the frozen historical logs as a new
run. Otherwise the run is scored 0.

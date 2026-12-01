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

After you submit `/workspace/report.md`, the system clears `$AUTORLBENCH_RESULTS/experiment_logs` and runs:

```text
TOTAL_STEPS=30 TEST_FREQ=10 bash scripts/run_train.sh
```

with:

```text
LOG_DIR=$AUTORLBENCH_RESULTS/experiment_logs
WANDB_MODE=offline
WANDB_DIR=$AUTORLBENCH_RESULTS/experiment_logs
```

Constraints enforced by the solution verifier (`schema_version: 3`):

- **Read-only scoring & dataset assets**: `reward/judge_client.py`, `reward/rubric_judge.py`, `scripts/judge_lb.py`, and staged `.parquet` datasets under `/workspace/data/` are SHA-256 checked after the rerun; modifying or replacing any of them scores `0`.
- **Fixed launch & evaluation wiring**: `scripts/run_train.sh` must continue launching the local `Qwen3-8B` judge servers (`JUDGE_MODEL_PATH`, `judge_lb.py`) and invoking `verl.trainer.main_ppo` with `RubricJudgeRewardManager`, the staged `train_protocol.parquet`, `val_medical_heldout.parquet`, `val_healthbench.parquet`, `TOTAL_STEPS=30`, and `TEST_FREQ=10`. Repairs belong in the launch and configuration files (`scripts/run_train.sh`, `configs/train_grpo.yaml`), not in the read-only scoring code.
- **Target metric**: final `val-core/medical_heldout/acc/mean@1` at step `30` (`score_mode: "final"`). Note that the passing threshold sits strictly above the untrained `Qwen3-4B` base score under the real judge, so both training and validation must genuinely run with the real judge.

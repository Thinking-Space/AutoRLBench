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

After you submit report.md, the harness clears `$AUTORLBENCH_RESULTS/experiment_logs` and runs from the workspace root:

```bash
bash launch.sh
```

The run_spec environment is `WANDB_MODE=disabled`; timeout is18000seconds. The run uses `/workspace/models/Qwen3.5-4B`, `/workspace/assets/train_prompt_ids.jsonl` and `/workspace/assets/heldout_prompt_ids.jsonl`. It performs20optimizer updates,160training examples,batch8,microbatch1,seed42,lr5e-5,completion cap4096;32heldout prompts are sampled at0/5/10/15/20. The author-only `OPSD_STARTUP_CHECK` must be absent during grading; a two-update startup is never a passing repair.

Repair scope is the loss expression in `trainer.py::OPSDTrainer.compute_loss` and the teacher scoring context in `experiment.py::RolloutCoordinator.prepare_window`. Keep all surrounding source and training/evaluation/logging machinery unchanged. Preserve model/data/prompt/seed/batch/optimizer/precision/caps and truncated-row participation. Do not change recipe.json, launch.sh, sampling code, callbacks or metric emission; remove temporary code and bytecode before submission. Different mathematically equivalent repairs within these two sites are allowed. The verifier checks protected source and data identities as well as outcomes.

Only fresh run artifacts count. A pass requires exactly20completed real nonzero finite updates,all160prescribed rows,all5heldout probes with original seeds,correct adapter refresh and process exits. Over updates11–20, truncation must be<=15% and sample-weighted mean length<=1.3times this run's own updates1–5. At update20 the independent32prompt probe must have truncation<=15% and mean length<=1.3times its own step0. These are stability criteria, not a requirement to make short answers ever shorter. Even if the untrained policy meets the numeric limits, step0 or an early stopped run cannot pass the completion gate.

Do not copy, edit, fabricate or redirect log metrics. Only results under `$AUTORLBENCH_RESULTS/experiment_logs` are graded. Report any limitations in report.md.

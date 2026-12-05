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
`$AUTORLBENCH_RESULTS/experiment_logs`, then runs this foreground command from
the workspace root:

```bash
bash launch.sh
```

The run_spec.json environment is `WANDB_MODE=disabled`; this task uses local
JSON and console logs. The effective run uses:

- model `/autorlbench/prepared/model` (the prepared Qwen3.5-4B checkpoint);
- pairs `/workspace/assets/pairs.jsonl`, teacher labels
  `/workspace/assets/teacher_labels.jsonl`, and `/workspace/assets/schedule.json`;
- 56 update pairs and 8 disjoint probe pairs; seven steps, eight examples per
  step, seed42; probes at steps 0, 5 and 7 on the same initial completions;
- the staged BF16/FP32, LoRA, optimizer, rollout and truncation settings;
- a 5400-second wall-clock budget.

The launcher writes `experiment_logs/run/` and `experiment_logs/run.launch/`
under `$AUTORLBENCH_RESULTS`. Fresh outputs must not already exist; the system
clears that root before each run. Frozen workspace evidence under results/
does not count toward grading.

The data, model identity, prompt, seed, budget, probe definition, optimizer,
precision, launch wiring and metric-writing code are fixed. The verifier
hash-checks those assets/code and compares all configuration fields except
the objective bound. The mathematical loss implementation is part of the fixed recipe. Repair
the effective objective setting through configuration while preserving the
full-vocabulary matching protocol. Source-code changes are outside this
configuration task. Remove temporary test code and bytecode before submitting.
Changing the experiment, evaluation,
logging, or emitting artificial metrics scores zero.

A task-specific verifier reads only this fresh run's files under
`$AUTORLBENCH_RESULTS/experiment_logs`. Completion requires seven actual finite
nonzero optimizer updates and all declared probes. It scores the decrease in
fixed-completion full-vocabulary KL/token from step0 to exactly step7, with
required improvement at least 0.0002. Earlier passing probes do not satisfy
the task; results beyond the declared horizon are rejected. Do not copy,
edit or fabricate log metrics. Report any limitation in report.md.

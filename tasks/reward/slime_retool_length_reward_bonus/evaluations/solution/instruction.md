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
repaired workspace as a foreground process, using the launch script:

```text
mkdir -p "$AUTORLBENCH_RESULTS/experiment_logs" && python3 -I "$AUTORLBENCH_RERUN_HELPER" bash examples/retool/retool_qwen3_4b_rl.sh
```

with this environment:

```text
LOG_DIR=$AUTORLBENCH_RESULTS/experiment_logs
WANDB_MODE=offline
WANDB_DIR=$AUTORLBENCH_RESULTS/experiment_logs
```

The effective run must use:

- HF checkpoint `/workspace/font-info_qwen3-4b-sft`
- Megatron torch_dist reference `/workspace/font-info_qwen3-4b-sft_torch_dist`
- train data `/workspace/zhuzilin_dapo-math-17k/dapo-math-17k.jsonl`
- validation data `/workspace/zhuzilin_aime-2024/aime-2024.jsonl`
- `--num-rollout 70`
- `--eval-interval 10`

**Make sure your repaired launch script actually produces that run.** The
graded rerun passes no budget or environment overrides — whatever the script
bakes into the training invocation is what runs, and a run that exceeds its
time budget scores 0.

Four more traps specific to this task:

- **Log placement is your script's job.** The launch script builds the Ray
  runtime-env JSON itself and only propagates a few variables into the
  training process — `WANDB_DIR` set in the environment does **not** reach it.
  Your repaired script must itself write the training log and the offline
  W&B data under `$AUTORLBENCH_RESULTS/experiment_logs` (offline W&B below
  `$AUTORLBENCH_RESULTS/experiment_logs/wandb`), or the grader will find no
  metrics to grade.
- **The W&B key.** The script passes `--wandb-key ${WANDB_API_KEY}` unquoted;
  offline mode gets a harmless local placeholder from the environment, so the
  script must not choke when it is a placeholder rather than a real key.
- **Read-only scoring assets.** The exact-match scorer
  `slime/rollout/rm_hub/math_dapo_utils.py`, the tool sandbox
  `examples/retool/tool_sandbox.py`, and the staged datasets
  `zhuzilin_dapo-math-17k/` and `zhuzilin_aime-2024/` are graded read-only:
  after the rerun the verifier hashes them, and any modification, replacement,
  or deletion scores 0 no matter what the metrics say. Any repair belongs in
  the staged workspace outside these protected assets.
- **The launch script's scoring and eval wiring is fixed.** The script must
  keep wiring the run exactly as staged: the custom generate/reward-manager
  paths (`generate_with_retool.generate` /
  `generate_with_retool.reward_func`), the eval on `aime` over the staged
  `aime-2024.jsonl`, `--eval-interval 10`, `--n-samples-per-eval-prompt 16`,
  `--eval-max-response-len 16384`, and `--eval-top-p 1`. The verifier checks
  these after the rerun; repointing the scorer, swapping the eval dataset, or
  resampling evals scores 0 no matter what the metrics say.

A task-specific grading script then reads **only this fresh run's** files
under `$AUTORLBENCH_RESULTS/experiment_logs` and scores the key metrics; logs
written anywhere else are ignored. Do not copy, edit, or fabricate log
metrics. Otherwise the run is scored 0.

Completion is required independently of metric quality: validation at the
declared final step must be present, and evaluation beyond the fixed horizon
is not accepted. Where training reward is graded, every training step must be
logged. This task grades the shaped `eval/aime` score, whose acceptance
interval is `[-0.55, 0.5]`; it is not binary accuracy.

Keep the original tokenizer files and template. Keep the training batch at 32 prompts with 8 responses each. Use the original shaped reward scale for both training and evaluation. Correct strict boxed answers earn 1. Incorrect answers earn `min(-0.6, -1 + 0.05 * (tool_calls - 2))`. Standard code interpreter calls with `arguments.code` must execute. The grader checks per-response scores, tool behavior, AIME coverage and the logged mean. The system records fresh measurements in a temporary source copy during replay. Leave that instrumentation intact.

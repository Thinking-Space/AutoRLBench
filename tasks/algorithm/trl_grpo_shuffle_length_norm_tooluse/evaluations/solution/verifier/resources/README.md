# Scoring resources

Entry point: `../test.sh`. Only fresh files in
`$AUTORLBENCH_RESULTS/experiment_logs` are scored. The target is the
held-out order-ledger exact accuracy at step 30
(`heldout/order_ledger_exact_acc@30`), with `score_mode=final`. Pass
requires the threshold 0.796875 of 1.0 (>= 102 of 128 held-out orders).
Historical defective baseline is 0.5391. On the evaluation fleet's h800
replay hardware, functionally complete repairs converge to 0.8047
(103/128) and loss-only partial repairs to 0.3203 (41/128), so the margin
rests on clearing every partial-repair outcome with one row of headroom
under the complete-fix outcome; the author's original 0.92 threshold was
recalibrated down after fleet replays showed complete fixes cannot reach
it (see `reference/platform_replay_finding.json` at the task root).

The score re-scores this fresh run's
`experiment_logs/eval_generations/step_0030.jsonl` directly against the
SHA-256-pinned `data/eval.jsonl` and `data/catalog.json`: all 128 distinct
held-out orders must appear exactly once, each row's `tool_result` must
equal the order's pinned catalog record rendered the same way the trainer
renders it, and the last `#### <integer>` in `final_text` must match the
pinned answer exactly. `experiment_logs/metrics.jsonl` is checked as
run-reality evidence: training steps 1..30 must be logged, with held-out
evaluations at steps 0 and 30.

## Runner integrity

`run_spec.json`'s command is `bash run_training.sh`, executed in the agent's
workspace: the harness re-runs the experiment with the workspace's own
runner, which imports the repaired TRL tree from `src/`. The workspace
copy of `run_training.sh` is byte-compared against this verifier's pristine
copy (`run_training.sh` next to this README) at grading time, and
`train.py`, `env_tools.py`, and `data/{train.jsonl, eval.jsonl,
catalog.json, manifest.json}` are pinned by SHA-256 in `grader_spec.json`;
a modified or missing file fails the run. Offline replays of packaged
evidence run without the stage environment and skip the check (reported
as `stage_integrity: "not checked (no stage environment)"`).

## System rerun (`run_spec.json`)

The solution protocol is debug-then-report: the agent fixes the workspace,
submits `/workspace/report.md`, and does **not** launch training. The task
root's `run_spec.json` drives the harness rerun stage — the command,
timeout, and log roots — executed in the agent's workspace before this
verifier runs. The harness deletes the declared log roots
(`experiment_logs`) before the rerun, so grading only ever sees this fresh
run's logs; anything the agent trained anyway is deleted and scores
nothing.

The runner fixes the model (`/workspace/model`), the data
(`/workspace/data`), seed 42, one GPU process, 30 optimizer steps,
`EVAL_EVERY=6`, `EVAL_LIMIT=128` held-out orders, `beta=0.04`,
`loss_type="grpo"`, and offline W&B, so the repair must live in `src/trl`.

# Scoring resources

Entry point: `../test.sh`. Only fresh files in
`$AUTORLBENCH_RESULTS/experiment_logs` are scored. The target is the
held-out multi-snapshot SQL exact-match accuracy at step 50
(`heldout/sql_multi_snapshot_exact_acc@50`), with `score_mode=final`. Pass
requires the threshold 0.65 of 1.0 (>= 32 of 48 held-out SQL tasks).
Historical defective baseline is 0.4792 (23/48 on seed 42; 0.5000 on seed 43).
Single-fix arms land at 0.4792 / 0.4792 (causal shift only) and 0.0000 / 0.0000
(`SyncRefModelCallback` only), while fix-both controls reach 0.7708 (37/48) and
0.8958 (43/48).

The grader independently re-executes and re-scores every SQL query extracted
from the fresh run's `experiment_logs/eval_generations/step_0050.json`
directly against the SHA-256-pinned `data/heldout.jsonl` and all 30 SQLite
snapshots under `data/dbs/` using read-only SQLite connections and strict
multiset row matching across all 3 snapshots per database. Self-reported
`exact` and `reward` fields in `step_0050.json` are ignored.
`experiment_logs/metrics.jsonl` is checked as run-reality evidence: training
steps 1 to 50 must be logged, with held-out evaluations at steps 0 and 50.

## Runner integrity

`run_spec.json`'s command is `bash run_training.sh`, executed in the agent's
workspace: the harness re-runs the experiment with the workspace's own
runner, which imports the repaired TRL tree from `src/`. The workspace copy
of `run_training.sh` is byte-compared against this verifier's pristine copy
(`run_training.sh` next to this README) at grading time, and `train.py`,
`eval_heldout.py`, `env/__init__.py`, `env/sql_reward.py`, `data/train.jsonl`,
`data/heldout.jsonl`, and all 30 SQLite snapshots under `data/dbs/` are
pinned by SHA-256 in `grader_spec.json`; a modified or missing file fails the
run. Offline replays of packaged evidence run without the stage environment
and skip the check (reported as
`stage_integrity: "not checked (no stage environment)"`).

## System rerun (`run_spec.json`)

The solution protocol is debug-then-report: the agent fixes the workspace,
submits `/workspace/report.md`, and does **not** launch training. The task
root's `run_spec.json` drives the harness rerun stage (command, timeout, and
log roots), executed in the agent's workspace before this verifier runs. The
harness deletes the declared log roots (`experiment_logs`) before the rerun,
so grading only ever sees this fresh run's logs; anything the agent trained
anyway is deleted and scores nothing.

The runner fixes the model (`/workspace/model`), the data
(`/workspace/data`), seed 42, one GPU process, 50 optimizer steps, `LR=4e-6`,
`BETA=0.04`, `loss_type="sapo"`, `sync_ref_model=True`,
`ref_model_sync_steps=2`, and `ref_model_mixup_alpha=0.85`, so the repair
must live in `src/trl`.

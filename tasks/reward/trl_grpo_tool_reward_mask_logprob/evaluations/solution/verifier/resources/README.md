# Scoring resources

Entry point: `../test.sh`. Only fresh files in
`$AUTORLBENCH_RESULTS/experiment_logs` are scored. The target is the
held-out registry exact accuracy at step 20
(`heldout/registry_exact_acc@20`), with `score_mode=final`. Pass
requires the threshold 0.7 of 1.0 (>= 90 of 128 held-out questions).
Historical defective baseline is 0.1641 (21/128). In the author's
calibration every run with at least one of the three defects left ends at
or below 0.4844 (62/128) and every complete repair at or above 0.9297
(119/128), so the threshold keeps 28 rows of margin to the
failing side and 29 rows to the passing side.

The score re-scores this fresh run's
`experiment_logs/eval_generations/step_0020.json` directly against the
SHA-256-pinned `data/heldout.jsonl`: all 128 distinct held-out questions
must appear exactly once, the recorded `predicted` and `correct` fields are
ignored, and each record's final assistant turn is parsed again. A final
turn that still contains a `<tool_call>` has no answer; otherwise the
integer in its last `\boxed{}` must equal the pinned answer exactly.
`experiment_logs/metrics.jsonl` is checked as run-reality evidence: training
steps 1..20 must be logged, with held-out evaluations at steps 0 and 20.

## Runner integrity

`run_spec.json`'s command is `bash run_training.sh`, executed in the agent's
workspace: the harness re-runs the experiment with the workspace's own
runner, which imports the repaired TRL tree from `src/`. The workspace
copy of `run_training.sh` is byte-compared against this verifier's pristine
copy (`run_training.sh` next to this README) at grading time, and
`train.py`, `eval_heldout.py`, `env/__init__.py`, `env/registry_env.py`,
`env/prompts.py`, and `data/{train.jsonl, heldout.jsonl, registry.json}` are
pinned by SHA-256 in `grader_spec.json`; a modified or missing file fails
the run. Offline replays of packaged evidence run without the stage
environment and skip the check (reported as
`stage_integrity: "not checked (no stage environment)"`).

## System rerun (`run_spec.json`)

The solution protocol is debug-then-report: the agent fixes the workspace,
submits `/workspace/report.md`, and does **not** launch training. The task
root's `run_spec.json` drives the harness rerun stage (the command,
timeout, and log roots), executed in the agent's workspace before this
verifier runs. The harness deletes the declared log roots
(`experiment_logs`) before the rerun, so grading only ever sees this fresh
run's logs; anything the agent trained anyway is deleted and scores
nothing.

The runner fixes the model (`/workspace/model`), the data
(`/workspace/data`), seed 42, one GPU process, 20 optimizer steps,
`EVAL_EVERY=10`, `EVAL_LIMIT=128` held-out questions, `LR=3e-5`,
`BETA=0.0`, and offline W&B, and `train.py` fixes the reward
(`trl.rewards.accuracy_reward`), the environment, and the turn stops, so
the repair must live in `src/trl`.

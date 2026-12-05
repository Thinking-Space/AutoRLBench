# Reference repair

Two edits are required, both inside the vendored TRL tree
(`fix.diff`, applied from the workspace root):

1. `src/trl/trainer/callbacks.py::SyncRefModelCallback._sync_target_model`:
   line 127 swaps `target_param` (the reference model) and `copy_param` (the
   active policy), writing
   `copy_param.data.mul_(1.0 - alpha).add_(target_param.data, alpha=alpha)`
   instead of updating `target_param`. Every 2 optimizer steps, this blends
   the active policy 85% back toward the frozen step-0 reference model.
   Restore
   `target_param.data.mul_(1.0 - alpha).add_(copy_param.data, alpha=alpha)`.
2. `src/trl/trainer/grpo_trainer.py::GRPOTrainer._get_per_token_logps_and_entropies`:
   lines 1525 to 1539 pass `model_inputs["logits_to_keep"] = logits_to_keep`
   without `+ 1` and omit `logits = logits[:, :-1, :]` before slicing
   `logits[:, -logits_to_keep:, :]`, scoring each completion token `y_t` from
   its own position rather than position `t - 1`. Restore
   `model_inputs["logits_to_keep"] = logits_to_keep + 1` and
   `logits = logits[:, :-1, :]`.

Fixing only one of the two fails the threshold. The 8-arm calibration
(2 seeds x 4 arms, `calibration_summary.json`, RTX 4080 Laptop) shows the
shipped defective arms at 0.4792 / 0.5000, the causal-shift-only single-fix
arms at 0.4792 / 0.4792, the `SyncRefModelCallback`-only single-fix arms
collapsing to 0.0000 / 0.0000, and the fix-both controls at 0.7708 / 0.8958.

The pass threshold is `required_final_score = 0.65` (>= 32/48). It clears
every defective and partial-fix arm by at least +0.1500 (+8 tasks) while
leaving conservative cross-hardware headroom below both control seeds
(0.7708 and 0.8958, and 0.7292 = 35/48 in the end-to-end container replay).
The harness rerun uses seed 42.

The grader independently re-executes and re-scores every SQL response in the
fresh run's `experiment_logs/eval_generations/step_0050.json` against the
pinned `data/heldout.jsonl` and all 30 SQLite snapshots under `data/dbs/`
(48 distinct held-out tasks, strict multiset row match across all 3
snapshots), verifies `metrics.jsonl` run reality (steps 1 to 50, evals at
steps 0 and 50), and enforces runner, code, and data integrity by
byte-compare and SHA-256 pins.

Offline replay: `AUTORLBENCH_RESULTS=<dir> bash
evaluations/solution/verifier/test.sh` with `<dir>/experiment_logs`
containing an arm's `eval_generations/step_0050.json` and `metrics.jsonl`
reproduces the pass/fail outcome without a GPU (the stage-integrity check is
skipped without `AUTORLBENCH_WORKSPACE`; set `AUTORLBENCH_WORKSPACE` to the
staged workspace to enable it).

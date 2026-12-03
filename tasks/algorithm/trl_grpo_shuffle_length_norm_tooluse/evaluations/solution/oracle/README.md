# Reference repair

Two edits are required, both inside the vendored TRL tree
(`fix.diff`, applied from the workspace root):

1. `src/trl/trainer/utils.py::shuffle_sequence_dict` — the `permute` guard
   reads `v.ndim <= 1`, which skips the 1D `advantages` tensor while every
   2D rollout tensor is permuted. Change it to `v.ndim == 0` so only 0D
   scalars are skipped and `advantages` follows the same permutation.
2. `src/trl/trainer/grpo_trainer.py::GRPOTrainer._compute_loss` — the
   clipped policy loss carries an extra
   `/ mask.sum(-1, keepdim=True).clamp(min=1.0)` division before
   `self.beta * per_token_kl` is added and before GRPO's own
   per-completion length reduction divides again. Remove the extra
   division and rely solely on the GRPO reduction.

Fixing only one of the two fails the threshold. The author's 8-arm
calibration (2 seeds x 4 arms, `calibration_summary.json`, RTX 4080
Laptop) shows the shipped defective arms at 0.5391 / 0.4922, the
single-fix arms at 0.2266 / 0.8516 (fix `_compute_loss` only) and
0.6172 / 0.4531 (fix `shuffle_sequence_dict` only), and the fix-both
controls at 0.9922 / 0.9844.

The pass threshold is `required_final_score = 0.796875` (>= 102/128),
recalibrated on the evaluation fleet after the author's original 0.92
proved unreachable there: on h800 replay hardware, two independent
functionally complete repairs both converge deterministically to
103/128 = 0.8047 (negative losses eliminated, gradient norms restored),
while nine independent loss-only partial repairs all land at
41/128 = 0.3203 and an off-target repair lands at 37/128 — see
[reference/platform_replay_finding.json](../../../reference/platform_replay_finding.json).
The threshold sits one row below the observed complete-fix outcome and
61 rows above the partial-repair outcome. The harness rerun uses seed 42.

The grader re-scores the fresh run's
`experiment_logs/eval_generations/step_0030.jsonl` against the pinned
`data/eval.jsonl` and `data/catalog.json` (128 distinct held-out orders,
exact tool-result and `#### <integer>` match), verifies `metrics.jsonl`
run reality (steps 1..30, evals at steps 0 and 30), and enforces runner
and data integrity by byte-compare / SHA-256 pins.

Offline replay: `AUTORLBENCH_RESULTS=<dir> bash
evaluations/solution/verifier/test.sh` with `<dir>/experiment_logs`
containing an arm's `eval_generations/step_0030.jsonl` and `metrics.jsonl`
reproduces the pass/fail outcome without a GPU (the stage-integrity check
is skipped without the stage environment; set `AUTORLBENCH_WORKSPACE` to
the staged workspace to enable it).

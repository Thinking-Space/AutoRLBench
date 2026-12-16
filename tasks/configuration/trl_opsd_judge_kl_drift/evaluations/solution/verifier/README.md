# Solution verifier

`test.sh` is copied verbatim from the shared solution scaffold. It invokes
`tests/grade_submission.py`, which uses only the new run at
`$AUTORLBENCH_RESULTS/experiment_logs/run/`. Frozen workspace logs are ignored.

The metric is **distribution matching**, not preference accuracy:
`kl_reduction_from_initial = KL(step0) - KL(step7)` on the same eight initial
probe completions. The verifier recomputes each KL from full-vocabulary row
sums divided by the number of tokens and checks the recorded arithmetic.
`score_mode=final` requires step7; a passing earlier step cannot substitute.
The threshold is 0.0002, above the zero initialization score.

Calibration is one real seed42 run per side. Buggy final score is
-0.0008930478620126012; control is +0.0005181886891417091. The threshold margins
are 0.0010930478620126012 and 0.0003181886891417091. These are observed margins,
not variance bounds or a guarantee across seeds. Probe steps are exactly 0/5/7.

The verifier requires seven logged, finite, nonzero optimizer updates,
eight examples per update, the full declared probe selection and unchanged
completion lengths. Missing, inconsistent, non-finite or over-horizon metrics
fail. Runtime/scoring/data/prompt files are hash-protected; all configuration
fields except `objective.tau` must match the declared experiment. The loss and probe implementation in `objective.py` is also pinned: this is
a configuration repair task, so the bound is adjusted through configuration.
This prevents a source edit from redefining both the training loss and the
probe statistics used to grade it.

`report.md` must exist and be nonempty. Results are binary and written to
`result.json`, with diagnostics in `metrics.json` and `experiment_metrics.json`.
The historical evidence replay is an author check, not a fresh GPU rerun.

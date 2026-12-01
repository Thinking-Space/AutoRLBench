# Grading resources

The verifier entry point is `../test.sh`. It uses `grader_spec.json` to check the fixed budget and protected files. The score comes from fresh records under `$AUTORLBENCH_RESULTS/experiment_logs/training/`.

At step 2, `correct_completed_objective_updates_fraction` must reach 0.75. The numerator is the number of accepted optimizer updates and the denominator is the two required updates. The step-0 baseline is zero.

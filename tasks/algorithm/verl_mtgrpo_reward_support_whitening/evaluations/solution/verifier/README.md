# Solution verifier

`test.sh` runs `tests/grade_submission.py`. After checking the submission report and protected files, the verifier reconstructs each optimizer update from the fresh run's reward, advantage, policy, backward and optimizer records. The adapters must also pass 25 semantic cases in the Linux grading sandbox.

`correct_completed_objective_updates_fraction` measures the training mechanism. It is the number of accepted updates divided by two, so the value at step 2 can be 0, 0.5 or 1. The threshold of 0.75 requires both updates. One buggy run scored 0 and one control run scored 1. The smaller margin was 0.25 on the control side. The verifier writes `metrics.json` and `result.json` under `$AUTORLBENCH_RESULTS`. [Calibration summary](../../issue/verifier/provenance/calibration/solution-20261130-06/summary.json)

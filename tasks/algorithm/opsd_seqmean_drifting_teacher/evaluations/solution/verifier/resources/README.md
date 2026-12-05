# Fresh-run solution verifier

The system reruns `bash launch.sh`; the agent submits report.md and never launches training. The canonical test.sh invokes tests/grade_submission.py. Only `$AUTORLBENCH_RESULTS/experiment_logs/run` is scored. Exactly20finite nonzero updates,all160rows,all5heldout probes,unchanged data/seed/config and protected source are required; startup orstep0 evidence is rejected. Loss normalization is additionally checked by an independent unequal-length CPU gradient witness.

Late training truncation<=0.15,late/own-early mean length<=1.3,final heldout truncation<=0.15,and final/initial heldout mean length<=1.3 must all hold. Scores are binary. Thresholds were predeclared for the paired run; the final heldout stability gate reuses the same bounds. Single seed,one run per side; no variance claim. Initial health is deliberately not sufficient. Buggy late truncation83.75% misses by68.75percentage points; control2.5% clears by12.5points. Control late/early1.04724 clears length bound by0.25276.

The AST guard permits arithmetic changes only at the loss site and adapter-disabling context only at the teacher scoring site. Surrounding rollout,optimization,metric/probe code and imports remain pinned; no code additions,bytecode or symlinked inputs. Raw model weights are not verifier resources.

# Solution verifier

`test.sh` executes `tests/grade_submission.py`, verifying `/workspace/report.md`,
`protected_files` SHA-256 hashes, `run.sh`, and independently re-scoring all 40
held-out validation incidents at step `10` with threshold `0.68`.

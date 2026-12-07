# Private grading resources

- `grader_spec.json` fixes the full horizon, numerical tolerance and support pin.
  Its schema version 1 is this numerical grader's format, rather than the text-log
  parser's unrelated schema. `historical_final_baseline=2` is the independently
  recomputed original control count.
- `source_manifest.json` pins the complete defective workspace and pristine
  model source text for private structural admission. No pristine tree is
  delivered to the agent.
- `source_admission.py` validates stateless tensor bodies and thin wrappers
  without importing workspace code or selecting a decoder by name.
- `numerical_checks.py` independently computes high-precision references and
  forward/VJP checks, including preservation checks for additional admitted
  utilities. Its mathematical reference is audited with Decimal.
- `grade_worker.py` reads fresh real-training captures and checks the admitted
  effective production component in a separate isolated-Python CPU process.

Only fresh rerun artifacts are scored. The shared harness enforces report
submission, offline isolated execution, fresh log roots and successful shutdown.
The task grader adds source admission, exact completion and numerical checks.

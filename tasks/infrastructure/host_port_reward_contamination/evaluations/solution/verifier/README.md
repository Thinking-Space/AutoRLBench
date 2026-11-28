# Deterministic solution verifier

The verifier grades the final point at step 12 (`score_mode: final`), not an earlier peak. The required `eval/correct_action_probability` is 0.6. This is 0.331059 above the defective arm's 0.268941 and 0.202184 below the control arm's 0.802184; it also exceeds the control's step-0 value 0.268941, so an untrained repair cannot pass. Both `total_bind_failures` and `total_foreign_service_reads` must be zero.

Calibration uses one official shared-image run per arm with identical seed, budget, and byte-identical `train.py`; only `environment.py` differs. No variance estimate is claimed. The verifier requires a non-empty `report.md`, hashes `train.py`, requires the declared final step, rejects values outside [0, 1], and reads metrics only from the fresh log root cleared and recreated by `run_spec.json`.

# Issue verifier — `verl_rubric_rl_additive_compensation`

Uses the standard AutoRLBench LLM-judge verifier (`test.sh` -> `judge.py` with `judge_prompt.md` and `oracle.md`). Passing requires `verdict_score == 1.0`, `root_cause_score > 0.8`, and `evidence_score > 0.8`.

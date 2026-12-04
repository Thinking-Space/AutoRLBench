# Issue tier verifier

`test.sh` invokes `judge.py` to compare `$AUTORLBENCH_RESULTS/agent_answer.md` against the hidden `oracle.md` using `judge_prompt.md`. Scoring weights verdict / root cause / evidence at `0.2 / 0.6 / 0.2` where passing requires `verdict_score == 1.0`, `root_cause_score > 0.8`, and `evidence_score > 0.8` (per `judge.py`). Requires `AUTORLBENCH_JUDGE_MODEL`, `OPENAI_BASE_URL`, and `OPENAI_API_KEY`; writes `$AUTORLBENCH_RESULTS/result.json` and `$AUTORLBENCH_RESULTS/judge-raw.json`.

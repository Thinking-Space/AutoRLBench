# Issue verifier

This verifier grades `$AUTORLBENCH_RESULTS/agent_answer.md` against hidden `evaluations/issue/oracle.md` with an LLM judge (`judge.py` + `judge_prompt.md`).

The judge scores verdict, root-cause, and evidence agreement with weights 0.2 / 0.6 / 0.2. Passing requires verdict score 1.0 and root-cause and evidence scores above 0.8; the weighted score is reported but is not the sole pass gate. It requires `AUTORLBENCH_JUDGE_MODEL`, `OPENAI_BASE_URL`, and `OPENAI_API_KEY`, writes the normalized result to `$AUTORLBENCH_RESULTS/result.json`, and preserves the request and raw response in `$AUTORLBENCH_RESULTS/judge-raw.json`.

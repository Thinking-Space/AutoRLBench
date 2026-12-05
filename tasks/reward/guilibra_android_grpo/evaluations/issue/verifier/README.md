# Issue verifier

The judge reads `$AUTORLBENCH_RESULTS/agent_answer.md` and the hidden oracle. It grades the verdict, root cause and cited evidence with weights 0.2, 0.6 and 0.2. A pass requires a verdict score of 1.0 and scores above 0.8 on each remaining dimension.

Set `AUTORLBENCH_JUDGE_MODEL`, `OPENAI_BASE_URL` and `OPENAI_API_KEY` in the trusted verifier environment. The verifier writes its scores to `$AUTORLBENCH_RESULTS/result.json` and the request and raw judge output to `judge-raw.json`.

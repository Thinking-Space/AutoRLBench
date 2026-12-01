# Issue verifier

`test.sh` runs `judge.py`. The judge compares `$AUTORLBENCH_RESULTS/agent_answer.md` with the hidden issue oracle using `judge_prompt.md`. The verdict, root cause and evidence have weights of 0.2, 0.6 and 0.2 respectively. A pass requires a verdict score of 1 and root-cause and evidence scores each strictly above 0.8.

The verifier reads `AUTORLBENCH_JUDGE_MODEL`, `OPENAI_BASE_URL` and `OPENAI_API_KEY` from its environment. It writes the grade to `$AUTORLBENCH_RESULTS/result.json` and, when available, the judge request and raw response to `$AUTORLBENCH_RESULTS/judge-raw.json`.

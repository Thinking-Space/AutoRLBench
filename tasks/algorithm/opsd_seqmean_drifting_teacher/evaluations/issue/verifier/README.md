# Issue verifier

The unchanged canonical LLM judge reads `$AUTORLBENCH_RESULTS/agent_answer.md` and the hidden oracle. Weights are verdict/root cause/evidence=0.2/0.6/0.2. Its actual pass gate additionally requires verdict_score=1 and root_cause_score>0.8 and evidence_score>0.8; weighted total alone cannot pass. Multiple causes receive partial root-cause credit when incomplete.

Requires AUTORLBENCH_JUDGE_MODEL, OPENAI_BASE_URL and OPENAI_API_KEY in the private verifier. Writes result.json and judge-raw.json to the results directory. No external judge was contacted during packaging tests.

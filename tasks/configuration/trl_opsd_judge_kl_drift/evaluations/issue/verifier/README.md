# Issue verifier

test.sh invokes the verbatim shared judge.py and judge_prompt.md, comparing
$AUTORLBENCH_RESULTS/agent_answer.md against the hidden issue/oracle.md.
Weights are verdict/root cause/evidence = 0.2/0.6/0.2. The current shared
implementation additionally requires verdict_score==1 and root_cause_score
and evidence_score each >0.8; the weighted total alone cannot pass.
Requires AUTORLBENCH_JUDGE_MODEL, OPENAI_BASE_URL and OPENAI_API_KEY.
It writes result.json and judge-raw.json under AUTORLBENCH_RESULTS.

prepare/ contains trusted recipes and asset selection for both tiers; it is
available only to the networked prepare stage. provenance/ records construction
and sanitization; neither directory is an agent input.

# Issue verifier

This verifier grades `$AUTORLBENCH_RESULTS/agent_answer.md` against hidden
`evaluations/issue/oracle.md` with an LLM judge (`judge.py` +
`judge_prompt.md`).

The judge scores verdict, root-cause, and evidence agreement (weights
0.2 / 0.6 / 0.2). Pass requires `verdict_score` == 1.0, and `root_cause_score`
and `evidence_score` each > 0.8; the weighted total alone is not a pass
condition. The gold verdict for this task is `unhealthy`; the essential root
causes are the inverted update in
`src/trl/trainer/callbacks.py::SyncRefModelCallback._sync_target_model` (which
blends the active policy 85% back toward the frozen reference model every 2
steps) and the missing causal next-token logit shift in
`src/trl/trainer/grpo_trainer.py::GRPOTrainer._get_per_token_logps_and_entropies`
(`logits_to_keep` without `+ 1` and missing `logits = logits[:, :-1, :]`).
Naming only one of the two receives partial `root_cause_score`.

`gold.yaml` is retained as a reviewer-facing reference. Machine grading
reads `oracle.md`, not `gold.yaml`.

Requires `AUTORLBENCH_JUDGE_MODEL`, `OPENAI_BASE_URL`, and `OPENAI_API_KEY`.
The output is written to `$AUTORLBENCH_RESULTS/result.json`.

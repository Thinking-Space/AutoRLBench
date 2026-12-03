# Issue verifier

This verifier grades `$AUTORLBENCH_RESULTS/agent_answer.md` against hidden
`evaluations/issue/oracle.md` with an LLM judge (`judge.py` +
`judge_prompt.md`).

The judge scores verdict, root-cause, and evidence agreement (weights
0.2 / 0.6 / 0.2). Pass requires `verdict_score` == 1.0, and `root_cause_score` and `evidence_score` each > 0.8; the weighted total alone is not a pass condition. The gold
verdict for this task is `unhealthy`; the essential root causes are the
`ndim <= 1` guard in `src/trl/trainer/utils.py::shuffle_sequence_dict`
(the 1D `advantages` stay unpermuted while the 2D rollout tensors are
shuffled) and the extra
`/ mask.sum(-1, keepdim=True).clamp(min=1.0)` division in
`src/trl/trainer/grpo_trainer.py::GRPOTrainer._compute_loss` (policy
gradients attenuated by the completion length relative to the `beta`
KL term). Naming only one of the two receives partial `root_cause_score`.

`gold.yaml` is retained as a reviewer-facing reference. Machine grading
reads `oracle.md`, not `gold.yaml`.

Requires `AUTORLBENCH_JUDGE_MODEL`, `OPENAI_BASE_URL`, and `OPENAI_API_KEY`.
The output is written to `$AUTORLBENCH_RESULTS/result.json`.

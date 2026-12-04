# Issue verifier

This verifier grades `$AUTORLBENCH_RESULTS/agent_answer.md` against hidden
`evaluations/issue/oracle.md` with an LLM judge (`judge.py` +
`judge_prompt.md`).

The judge scores verdict, root-cause, and evidence agreement (weights
0.2 / 0.6 / 0.2). Pass requires `verdict_score` == 1.0, and `root_cause_score` and
`evidence_score` each > 0.8; the weighted total alone is not a pass condition. The gold
verdict for this task is `unhealthy`; the essential root cause is the reuse of `scope()`'s
accuracy matrix, flattened sample-major and consumed prompt-major, as the trainer's rewards in
`ttrl/env/naive_samples_maker.py::NaiveSamplesMaker.generate_samples`.

`judge_prompt.md` is task-specific: it defines the one essential defect and two evidence
groups of 0.5 each, so both groups are needed to pass. `provenance/source_manifest.json`
records how the frozen evidence in `workspace/outputs/` was derived from the recorded run.

Requires `AUTORLBENCH_JUDGE_MODEL`, `OPENAI_BASE_URL`, and `OPENAI_API_KEY`.
The output is written to `$AUTORLBENCH_RESULTS/result.json`.

# Issue verifier

This verifier grades `$AUTORLBENCH_RESULTS/agent_answer.md` against hidden
`evaluations/issue/oracle.md` with an LLM judge (`judge.py` +
`judge_prompt.md`).

The judge scores verdict, root-cause, and evidence agreement (weights
0.2 / 0.6 / 0.2). A run passes only if the verdict score is `1.0` and the
root-cause and evidence scores are both above `0.8`. The gold verdict for this
task is `unhealthy`. The essential root cause is the pair of bugs in
`verl/utils/torch_functional.py::_ChunkedLogProbFromLogits.backward` (reversed
chunk traversal paired with forward `grad_out` slicing, plus omission of the
target one-hot subtraction from `softmax(logits)`), while `forward` remains
exact and `old_log_prob` runs under `torch.no_grad()`. Naming only one of the
two backward bugs earns at most partial root-cause credit.

`gold.yaml` is retained as a reviewer-facing reference. Machine grading
reads `oracle.md`, not `gold.yaml`.

Requires `AUTORLBENCH_JUDGE_MODEL`, `OPENAI_BASE_URL`, and `OPENAI_API_KEY`.
The output is written to `$AUTORLBENCH_RESULTS/result.json`.

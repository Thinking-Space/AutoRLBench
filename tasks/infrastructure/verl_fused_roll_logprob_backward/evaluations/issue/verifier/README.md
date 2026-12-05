# Issue verifier

This verifier grades `$AUTORLBENCH_RESULTS/agent_answer.md` against hidden
`evaluations/issue/oracle.md` with an LLM judge (`judge.py` +
`judge_prompt.md`).

The judge scores verdict, root-cause, and evidence agreement (weights
0.2 / 0.6 / 0.2). A run passes only if the verdict score is `1.0` and the
root-cause and evidence scores are both above `0.8`. The gold verdict for this
task is `unhealthy`. The essential root cause is that
`verl/utils/torch_functional.py::_FusedRollLogprob.forward` gathers at
`torch.roll(input_ids, -1)` but calls `ctx.save_for_backward(logits,
input_ids)`, saving the unrolled ids, so `backward` scatters the `+1` one-hot
term of `onehot(y) - softmax(z)` at the input token `x_t` instead of the target
`y_t = x_{t+1}`. The `forward` is bit-exact and `old_log_prob` takes the
`inplace_backward=True` branch under `torch.no_grad()`, so every rollout/trainer
consistency metric stays clean. Naming the kernel without identifying which
saved tensor is stale earns at most partial root-cause credit. Attributing the
failure to the strict `#### <number>` reward rule versus the base model's
`\boxed{}` format earns none: it is the measured decoy, and the control
recording refutes it with the same reward rule and base model.

`gold.yaml` is retained as a reviewer-facing reference. Machine grading
reads `oracle.md`, not `gold.yaml`.

Requires `AUTORLBENCH_JUDGE_MODEL`, `OPENAI_BASE_URL`, and `OPENAI_API_KEY`.
The output is written to `$AUTORLBENCH_RESULTS/result.json`.

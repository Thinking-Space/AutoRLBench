# Issue verifier

This verifier grades `$AUTORLBENCH_RESULTS/agent_answer.md` against hidden
`evaluations/issue/oracle.md` with an LLM judge (`judge.py` +
`judge_prompt.md`).

The judge scores verdict, root-cause, and evidence agreement (weights
0.2 / 0.6 / 0.2). A run passes only if the verdict score is `1.0` and the
root-cause and evidence scores are both above `0.8`. The weighted score is
reported but does not decide the pass. The gold verdict for this task is
`unhealthy`. The essential root cause is that the KL regularization
`run_gsm8k_grpo_kl.sh` configures never engages: verl applies the KL term to
the actor loss — and emits the `actor/kl_loss` / `actor/kl_coef` metrics, and
loads the reference policy — only when `actor.use_kl_loss=True`, which the
script never sets (default False), so the configured `kl_loss_coef=0.004`
and `kl_loss_type=low_var_kl` are parsed, printed in the config dump, and
ignored on every one of the 40 steps. Naming only a missing KL penalty
without the `use_kl_loss` gate earns at most partial root-cause credit.
Calling the run healthy, calling 0.004 too weak to matter, proposing
`use_kl_in_reward` as the intended path, or blaming a failed reference-model
load, the reward, the data, the sampler, the lr or checkpointing, is wrong.

`gold.yaml` is retained as a reviewer-facing reference. Machine grading
reads `oracle.md`, not `gold.yaml`.

Requires `AUTORLBENCH_JUDGE_MODEL`, `OPENAI_BASE_URL`, and `OPENAI_API_KEY`.
The output is written to `$AUTORLBENCH_RESULTS/result.json`.

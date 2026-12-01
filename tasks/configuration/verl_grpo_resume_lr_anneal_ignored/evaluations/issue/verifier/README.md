# Issue verifier

This verifier grades `$AUTORLBENCH_RESULTS/agent_answer.md` against hidden
`evaluations/issue/oracle.md` with an LLM judge (`judge.py` +
`judge_prompt.md`).

The judge scores verdict, root-cause, and evidence agreement (weights
0.2 / 0.6 / 0.2). A run passes only if the verdict score is `1.0` and the
root-cause and evidence scores are both above `0.8`. The weighted score is
reported but does not decide the pass. The gold verdict for this task is
`unhealthy`. The essential root cause is that the phase-2 resume in
`run_gsm8k_grpo_anneal.sh` silently discards the configured lr anneal:
with the default `actor.checkpoint.load_contents=[model,optimizer,extra]`,
`fsdp_checkpoint_manager.load_checkpoint` restores the phase-1 optimizer
`param_groups` (lr 2e-6) and the scheduler `base_lrs`, so every phase-2 step
trains and logs `actor/lr: 2e-06` while the config says 2e-07. Naming only a
wrong phase-2 lr without the resume mechanism earns at most partial
root-cause credit. Calling the run healthy, or blaming a corrupt checkpoint,
a failed weight load, the dataloader, the KL coefficient, the reward or the
data, is wrong.

`gold.yaml` is retained as a reviewer-facing reference. Machine grading
reads `oracle.md`, not `gold.yaml`.

Requires `AUTORLBENCH_JUDGE_MODEL`, `OPENAI_BASE_URL`, and `OPENAI_API_KEY`.
The output is written to `$AUTORLBENCH_RESULTS/result.json`.

# Issue verifier

This verifier grades `$AUTORLBENCH_RESULTS/agent_answer.md` against hidden
`evaluations/issue/oracle.md` with an LLM judge (`judge.py` +
`judge_prompt.md`).

The judge scores verdict, root-cause, and evidence agreement (weights
0.2 / 0.6 / 0.2). A run passes only if the verdict score is `1.0` and the
root-cause and evidence scores are both above `0.8`. The gold verdict for this
task is `unhealthy`: the run is unhealthy as a post-training experiment because
its held-out measurement is dead, not because its optimisation is.

The essential root cause is that `examples/data_preprocess/gsm8k.py` builds both
splits through one `make_map_fn(split)` and guards the line appending the
`#### <answer>` format instruction with `if split == "train"`, so all 1,319
held-out prompts are the bare GSM8K questions while both splits are scored by
the same `gsm8k.compute_score` default `method="strict"`, which returns 0
without a `#### N` in the last 300 characters. Observing that held-out responses
contain no `####`, or naming the strict extractor, without locating the guard in
prompt construction earns at most partial root-cause credit.

Two readings earn none. Calling the run healthy because training reward rises
fails: the experiment's own held-out metric reports `0.0000` at all four
evaluations and cannot support any conclusion. Reading the zero as policy
collapse or capability failure also fails: `actor/grad_norm` runs
`0.1232 -> 0.9066` and never reaches zero, `response/aborted_ratio` is exactly
`0`, and re-scoring the same frozen generations with verl's own
`method="flexible"` extractor gives `0.4617 -> 0.5390` against the control's
`0.4428 -> 0.5603`.

`gold.yaml` holds the machine-readable verdict, root cause, evidence metrics and
the one required repair. `provenance/source_manifest.json` records every
sanitising replacement applied to the shipped recording and every file dropped
from it.

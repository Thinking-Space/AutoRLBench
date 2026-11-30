# Recorded comparisons for the solution tier

All arms share the staged workspace's base and budget: Qwen2.5-1.5B-Instruct,
GRPO (verl, FSDP2 + async colocated vLLM 0.11), Countdown-Tasks-3to4
(32,768 train / 1,024 disjoint test), 70 optimization steps, batch 64 prompts
× 8 samples, lr 2e-6, 1 × H100. `fix.diff` restores the per-step sync and
carries the same microbatch-packing reductions the healthy controls were
recorded with; the runs below document both that canonical fix and the
alternative repairs that keep the deferred sync.

| arm | sync k | objective change | held-out val@70 | notes |
| --- | --- | --- | ---: | --- |
| control s42 | 1 | none | 0.2705 | `evaluations/issue/reference/control_k1_s42_metrics.jsonl` |
| control s43 | 1 | none | 0.2461 | `evaluations/issue/reference/control_k1_s43_metrics.jsonl` |
| defective s42 (shipped) | 64 | none | 0.0000 | reward exactly 0.0 after the step-64 sync |
| defective s43 | 64 | none | 0.0000 | `evaluations/issue/reference/defective_k64_s43_metrics.jsonl` |
| truncated IS s42 | 64 | `rollout_correction.rollout_is=token` (threshold 2.0), config-only | 0.2432 | `evaluations/issue/reference/tis_k64_s42_metrics.jsonl`; entropy stays 0.59 through the stale phase |
| score centering s42 | 64 | SC loss, top-32 head | 0.1621 | `sc_fix/sc_k64_s42_metrics.jsonl` |
| score centering s43 | 64 | SC loss, top-32 head | 0.2041 | `sc_fix/sc_k64_s43_metrics.jsonl` |
| score centering k=8 s42 | 8 | SC loss, top-32 head | 0.4238 | `evaluations/issue/reference/sc_k8_s42_metrics.jsonl`; the uncorrected k=8 ladder arm collapses to 0.0371 in the same window |
| SC + per-step sync s42 (partial, 33 steps) | 1 | SC loss, top-32 head | 0.4502 @ step 30 | `sc_fix/sc_k1_s42_partial_metrics.jsonl`; correction stays ~0.054 — the on-policy no-op property |

Both alternative-repair families clear the grader's ≥ 0.15 held-out bar on
the defective k=64 configuration, which is the point of recording them: the
defect is repairable through the objective as well as through the cadence,
and the grader scores the rerun either way. The score-centering arm
production details (workspace diff, per-arm launch knobs, unit test) are in
`sc_fix/provenance.md`.

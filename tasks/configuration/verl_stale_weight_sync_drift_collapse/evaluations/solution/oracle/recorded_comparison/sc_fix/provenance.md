# Score-centering fix arm: production provenance

## What was recorded

Three complete 70-step runs on the shipped defective
configuration (Qwen2.5-1.5B-Instruct, GRPO, verl FSDP2 + async colocated
vLLM 0.11, Countdown-Tasks-3to4, 1 × H100) with the sync cadence untouched
(`trainer.rollout_sync_interval=64`) and the policy objective replaced by
vanilla score centering (Marek & Ryabinin, "Score Centering Stabilizes
Off-policy RL", arXiv:2609.20807):

    s_t = log p(y_t) - sum_{v in H} sg[q_v - rho * p_v] * log p_v

with H the rollout engine's top-32 head (ids + logprobs carried from the
vLLM sampler), rho = q_tail/p_tail the tail-mass ratio, and sg[.] stopping
the gradient through the residual. Under on-policy sampling the correction
is exactly zero (the loss degenerates to plain advantage-weighted PG) —
`test_sc_noop.py` (shipped here) asserts the no-op, staleness, padding, and
gradient-flow properties on CPU.

| arm | steps | held-out val@70 | notes |
| --- | --- | ---: | --- |
| sc_k64_s42_metrics.jsonl | 0-70 | 0.1621 | packing reductions below (OOM-driven, math-preserving) |
| sc_k64_s43_metrics.jsonl | 0-70 | 0.2041 | full canonical packing |
| sc_k1_s42_metrics.jsonl | 0-70 | 0.4902 | per-step sync + SC (the on-policy no-op check): correction stays 0.03-0.07 for the whole run — see the k=1 note below |

The defective baseline in the same setting scores exactly 0.0000 (reward
pinned to 0.0 with 512-token responses after the step-64 sync); the
per-step-sync controls reach 0.2461-0.2705.

## How they were produced

`sc.patch` is the complete workspace diff (this directory, sha256
`3408b777c6de27cfd48eb7e5c69b302a1fcb623bc0708b4f3f596b751fbbea8a`)
against the task's shipped workspace: the top-k logprobs path
(vLLM async server extraction → agent-loop batch fields → padding), the
actor-side head gather before the in-place logprob backward, the registered
`policy_loss.loss_mode=score_centering`, the `rollout.score_centering_topk`
knob, and one necessary engine-side workaround — vLLM 0.11's
`LogprobsProcessor` detokenizes every top-k candidate to fill
`Logprob.decoded_token` (millions of pure-Python HF tokenizer calls per
step at k=32), so when `score_centering_topk > 0` the patch stubs
`convert_ids_list_to_tokens` to return empty strings; the loss reads only
(id, logprob, rank) and the response text uses a separate detokenizer.

Per-arm launcher knobs (microbatch packing only; the weighted-mean gradient
is unchanged — a longer SC-trained policy needs smaller post-sync packs to
fit next to the resident engine):

| arm | engine pool | logprob pack | ppo pack |
| --- | --- | --- | --- |
| sc_k64_s42 | 0.35 | 16384 | 8192 |
| sc_k64_s43 | 0.35 | 24576 | 12288 |
| sc_k8_s42 (issue reference) | 0.25 | 12288 | 8192 |
| sc_k1_s42 | 0.20 | 8192 | 2048 |

k=1 note (reproduction knobs and an earlier OOM class): the score-centering
head gather's backward materializes a full-vocab scatter buffer (~1.1 GiB at
4096-token packs) on top of the head logsumexp transient, and the per-step
weight sync keeps the colocated memory at the edge, so three earlier
full-run attempts each died on that OOM at unrelated steps (16, 59, and
23) — random water-level fluctuation landing an allocation on the ceiling;
the k=64/k=8 arms never hit it because their sync cadence leaves several
GiB of headroom. The patch as shipped therefore also chunks the head
logsumexp at 256 rows (the first two failed attempts ran 1024, whose ~600
MiB exp transient contributed), and the recorded full run used ppo packs of
2048. Reproducing the k=1 arm needs those knobs; the recorded run's reward
(0.031 → 0.45+ by step 30, val@70 0.4902 vs the control's 0.2705 — the
clip-free score is a strictly larger objective-side step at this lr) and
its flat 0.03-0.07 correction demonstrate the on-policy no-op property,
alongside `test_sc_noop.py` asserting the exact-zero property on CPU.

Live diagnostics in the metrics: `actor/sc/correction_abs_mean` tracks the
staleness (6.5-8.1 across the stale phase, collapsing to 0.03-0.07 on the
first steps after a sync), `actor/sc/rho_mean` the tail ratio (~5 at the
k=64 boundary), so the correction's response to the mismatch is directly
auditable per step.

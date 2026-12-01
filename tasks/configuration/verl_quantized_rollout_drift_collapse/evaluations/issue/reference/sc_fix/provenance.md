# Provenance: the score-centering repair arms

## What was run

Three arms on 2026-12-01 (2 x H100 devspace nodes; the same
`vllm0.11.0-torch2.8.0-flashattn2.8.3-cu128-py3.12` image the task pins), all
from a clone of this task's shipped workspace with the fp8 sync fix applied
by `environment/prepare.sh` exactly as shipped, plus `sc_t1.patch`:

| arm | launcher env | steps recorded |
| --- | --- | ---: |
| fp8 W + score centering, seed 1 | `ARM=sc_fp8_s1 MODE=sc SEED=1 STEPS=300` | 96 (archived to free the node for the seed-2 replication) |
| fp8 W + score centering, seed 2 | `ARM=sc_fp8_s2 MODE=sc SEED=2 STEPS=300` | 89 (node reclaimed by the cluster mid-run; per-step metrics synced to durable storage every 2 min, so the file ends where the arm was interrupted, with the post-collapse recovery holding) |
| bf16 + score centering (no-op sanity), seed 1 | `ARM=sc_bf16_s1 MODE=sc QUANT= SEED=1 STEPS=30` | 30 |

Recorded 2026-12-01 on 2 x H100 nodes (wuxi_train `speech-wx` for seed 1, the
bf16 sanity, and the first seed-2 launch; huhehaote `aiforai-2` for the seed-2
arm after the wuxi node was reclaimed mid-run — same pinned image, same H100
model). The launcher (`run_sc_arm.sh`) only appends Hydra overrides
(`actor_rollout_ref.actor.policy_loss.loss_mode=score_centering`,
`actor_rollout_ref.rollout.score_centering_topk=32`) on top of the shipped
`run_grpo.sh`; `QUANT=` (empty) is the documented knob of `run_grpo.sh` for the
bf16 control class. Everything else (data, model, lr, packing, seeds,
`free_cache_engine=False`, the 16384 MB sync bucket) is the shipped
configuration, byte-identical across arms. The model and the countdown source
parquet are the shipped pinned artifacts (the model via the OBS-cached copy of
the pinned revision, the data built by the shipped deterministic prep script:
32768 train / 1024 test, same as every recorded arm).

## The patch

`sc_t1.patch` (sha256 `b6ace72a8fc770f828c19ab5f890cd5b07a94f141dee42075842b74e3678485c`)
is a diff of the vendored verl (`7aed6b2`, with the shipped fp8 sync fix
applied) against the same tree with the score-centering objective added. It

- adds the `score_centering` policy-loss mode (`verl/trainer/ppo/core_algos.py`),
  the correction `sum_{v in H} sg(q_v - rho*p_v) * log p_v` with the
  tail-mass ratio `rho = q_tail / p_tail` clamped to [0, 10];
- requests the sampler's top-k logprobs from the rollout engine
  (`rollout.score_centering_topk`, plumbed through the agent loop and the
  async vLLM server; the head width is k+1 because the engine also returns
  the sampled token when it falls outside the top-k; padded head entries
  carry logprob -1e9 and are masked in the loss);
- gathers the trainer's logprobs on the head ids in the actor forward
  (`verl/workers/engine/fsdp/transformer_impl.py`), one token left-shifted so
  each head row meets the row that predicts its token.

It is a re-application of the port originally written and validated for the
staleness-collapse sibling task (`verl_stale_weight_sync_drift_collapse`,
whose recorded score-centering arms passed its solution grader); both tasks
vendor the same verl v0.8.0 generation, and the eleven hunks apply unchanged
(the legacy `dp_actor.py` path the sibling also patches does not exist at
`7aed6b2`). `test_sc_noop.py` (sha256 `a711657222b3cced84f27b020ce7c5c54e405f5481cecbeffb95093694b8c009`)
is the CPU unit test: on-policy correction exactly zero, staleness nonzero,
-1e9-padded entries finite and mass-neutral, gradient only through the
score's log-probabilities. All checks pass on the task image.

## Evidence layout

- `../sc_fix_summary.txt` — the narrative and verdict
- `../sc_fp8_s1_metrics.jsonl`, `../sc_fp8_s2_metrics.jsonl` — per-step metrics
  of the two fp8 arms (includes `actor/sc/correction_abs_mean`,
  `actor/sc/rho_mean`, `training/rollout_probs_diff_mean`)
- `../sc_bf16_s1_metrics.jsonl` — the no-op sanity arm

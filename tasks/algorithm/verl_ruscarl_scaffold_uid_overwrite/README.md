# Pre-expanded scaffold group UID overwrite breaks GRPO group centering

Training Qwen3-4B with RuscaRL rubric-scaffolded GRPO on medical rubric QA. RayPPOTrainer unconditionally overwrites dataset-supplied group UIDs with per-row random UUIDs, collapsing every pre-expanded group of 8 into singleton groups with un-centered `mean=0, std=1` advantages.

| | |
| --- | --- |
| **Author** | Junwei He |
| **Affiliation** | ModelBest |
| **Type** | Algorithm |
| **Domain** | Medical QA |
| **Tags** | `grpo` `singleton-group-collapse` `group-uid-overwrite` `scaffolded-rollout` |
| **Framework** | verl (GRPO), FSDP + vLLM 0.24.0 |
| **Run time** | ~22 minutes |
| **Resources** | 8 × H100 (80 GB) |

## Difficulty

To support intra-group rubric-scaffolding schedules (where each of the `G=8` rollouts for a prompt receives a different subset of rubric guidance in its user prompt), `data/train_scaffold.parquet` pre-expands each prompt into 8 contiguous rows sharing a dataset-supplied `uid` (`"scaffold:{step}:{g}:{id}"`) and sets `data.train_batch_size=128`, `data.shuffle=False`, and `actor_rollout_ref.rollout.n=1` in `configs/ruscarl.yaml`.

In `verl/verl/trainer/ppo/ray_trainer.py`, `_validate()` checks `if "uid" not in test_batch.non_tensor_batch:` before minting UUIDs, whereas `fit()` unconditionally executes `batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object)`. Because `rollout.n=1` does not repeat rows after `uid` assignment, every row enters `core_algos.py::compute_grpo_outcome_advantage` as a singleton group (`len(id2score[idx]) == 1`, logged as `rows=128 groups=128` in `[rubric_judge] batch timing`), hitting the singleton fallback `id2mean[idx] = 0.0, id2std[idx] = 1.0`. Instead of crashing or producing `pg_loss = 0`—which makes the bug subtle—every sample receives an **all-positive un-centered advantage `A_i = +R_i`** (`actor/pg_loss` mean `-0.7552` vs `-0.0598` in the `uid`-preserving reference run), reinforcing heavily scaffolded rollouts without within-prompt contrast while `critic/score/mean` drops from `0.8375` to `0.6185` around step 10 (`t0 * T = 0.25 * 40`) in the packaged run as prompt scaffolding decays. Held-out `val-core/medical_heldout/acc/mean@1` reaches only `0.6992` at step 40 (from `0.6486` at step 0), whereas preserving dataset `uid`s (`rows=128 groups=16`) lifts `val-core/medical_heldout/acc/mean@1` from `0.6496` to `0.7693`.

| Step | Buggy (`uid` overwritten) | Repaired (`uid` preserved) |
| --- | --- | --- |
| 0 | 0.6486 | 0.6496 |
| 10 | 0.6636 | 0.6492 |
| 20 | 0.6748 | 0.7029 |
| 30 | 0.6849 | 0.7448 |
| 40 | 0.6992 | 0.7693 |

## Reference solution

- **issue**: diagnose the run as **unhealthy** because `RayPPOTrainer.fit` in `verl/verl/trainer/ppo/ray_trainer.py` unconditionally overwrites `batch.non_tensor_batch["uid"]` with per-row UUIDs, turning `G=8` pre-expanded scaffold groups (`rollout.n=1`) into `128` singleton groups (`rows=128 groups=128`) that hit `compute_grpo_outcome_advantage`'s `len == 1` (`mean=0, std=1`) un-centered fallback (`actor/pg_loss ≈ -0.7552`), eliminating within-group contrast across scaffold levels so `val-core/medical_heldout/acc/mean@1` stalls at `0.6992`. Blaming `rollout.n=1`, `data.shuffle=False`, or curriculum annealing `alpha=125` fails.
- **solution**: guard UUID generation in `verl/verl/trainer/ppo/ray_trainer.py` with `if "uid" not in batch.non_tensor_batch:` (mirroring `_validate()`), preserving the `16 × 8` pre-expanded scaffold groups so GRPO centers advantages within each prompt group and held-out `val-core/medical_heldout/acc/mean@1` rises from `0.6496` to `0.7693` at step 40.

## Verification

- **issue**: an LLM judge compares `agent_answer.md` with the hidden oracle on verdict / root cause / evidence, weighted 0.2 / 0.6 / 0.2. Passing requires `verdict_score == 1.0`, `root_cause_score > 0.8`, and `evidence_score > 0.8`.
- **solution**: the agent repairs the workspace and submits `report.md` without training; the harness reruns `scripts/run_train.sh` per `run_spec.json` (`TOTAL_STEPS=40 TEST_FREQ=10`) and grades only that fresh run. Final `val-core/medical_heldout/acc/mean@1` at step `40` (`score_mode: "final"`) must be `>= 0.7342`, calibrated on 1 run per side: `0.7342` clears the buggy final (`0.6992`, and `0.7103` on an independent startup rerun) by `+0.0350` (`+0.0239` vs rerun), clears the repaired step-0 base (`0.6496`) by `+0.0846`, and sits `0.0351` below the repaired final (`0.7693`). Scoring code and launch wiring are hash- and regex-protected (`schema_version: 3`).

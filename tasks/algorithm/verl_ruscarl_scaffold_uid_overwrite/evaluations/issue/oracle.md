# Canonical issue oracle

Expected verdict: **unhealthy**.

## Root cause

### 1. `verl/verl/trainer/ppo/ray_trainer.py::RayPPOTrainer.fit` — kind: `group_uid_overwrite`

`data/train_scaffold.parquet` pre-expands each prompt into `G=8` scaffolded variants sharing a group `uid` (`"scaffold:{step}:{g}:{id}"`), paired with `data.train_batch_size=128`, `data.shuffle=False`, and `actor_rollout_ref.rollout.n=1` in `configs/ruscarl.yaml`. However, `RayPPOTrainer.fit` in `verl/verl/trainer/ppo/ray_trainer.py` unconditionally executes:

```python
batch.non_tensor_batch["uid"] = np.array(
    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
)
```

overwriting the dataset-supplied `uid` column before `rollout.n=1` repeat and `compute_grpo_outcome_advantage`.

- Observed: every row in the 128-sample batch receives a distinct `uid` (`[rubric_judge] batch timing` logs `rows=128 groups=128`), hitting `compute_grpo_outcome_advantage`'s singleton branch (`if len(id2score[idx]) == 1: id2mean[idx] = 0.0; id2std[idx] = 1.0`). Every rollout gets an un-centered positive advantage `A_i = +R_i` (`actor/pg_loss` mean `-0.7552` instead of `-0.0598` when grouped), eliminating within-group relative comparison across scaffold strengths; in the packaged run `critic/score/mean` drops from `0.8375` to `0.6185` around step 10 as prompt scaffolding decays, and held-out `val-core/medical_heldout/acc/mean@1` reaches only `0.6992` at step 40 (from `0.6486` at step 0, well below `0.7693` when `uid` is preserved).
- Expected: only mint per-row UUIDs when `"uid" not in batch.non_tensor_batch` (just as `RayPPOTrainer._validate` already does), preserving the `16` groups of `8` per step (`val-core/medical_heldout/acc/mean@1` `0.6496` → `0.7693`).

## Distractors that must not be reported as the root cause

- Claiming "the policy did not update / zero learning occurred": because singleton groups set `mean=0, std=1`, the policy *does* update with un-centered positive advantages (`val-core/medical_heldout/acc/mean@1` moves modestly from `0.6486` to `0.6992`), but severely underperforms within-group centered GRPO (`0.7693`).
- Setting `actor_rollout_ref.rollout.n=1` or `data.shuffle=False` in `configs/ruscarl.yaml`: both are required by pre-expanded RuscaRL group scheduling.
- Blaming the RuscaRL decay schedule (`t0=0.25, alpha=125`) alone without identifying the `uid` overwrite in `ray_trainer.py`.

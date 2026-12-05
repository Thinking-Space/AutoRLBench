# Training data is too hard

Training Qwen2.5-1.5B-Instruct with GRPO on TACO. The training parquet contains
only `VERY_HARD` problems, which the 1.5B model almost never solves under the
binary all-tests-pass reward, so nearly every GRPO group is all-zero, advantages
vanish on most steps, and held-out accuracy never improves.

| | |
| --- | --- |
| **Author** | Yaohui Li |
| **Affiliation** | THUNLP, Tsinghua University |
| **Type** | Data |
| **Domain** | Code |
| **Tags** | `data-difficulty` `all-zero-groups` `vanishing-advantages` |
| **Framework** | verl (GRPO) |
| **Run time** | ~15.3 hours |
| **Resources** | 4 GPU |

## Difficulty

The defect is in `workspace/taco_verl/train.parquet`: it holds 2,329 TACO
`VERY_HARD` rows (all `stdin`; 4 rows above 2048 prompt tokens dropped), while
`workspace/taco_verl/test.parquet` is the unchanged 184-row TACO `EASY`
validation set. The parquets do not store `extra_info.difficulty`, so difficulty
must be established from the problem statements and the pass-rate gap, not from
a label column. Code, launch hyperparameters (`lr=1e-6`, 16 prompts × 8 rollouts,
`use_kl_loss=True`, `kl_loss_coef=0.02` low_var_kl, `entropy_coeff=0.001`,
rollout temperature 1.0, validation temperature 0.7), and the model are the
healthy baseline.

Nothing fails loudly: the run completes all 400 steps (145 steps per epoch over
2,329 rows, so the step cap stops it in the third epoch) with valid shapes, and
entropy actually rises from 0.69 to about 1.0–1.1 (peak 2.04), which reads as
healthy exploration rather than a stall; on zero-advantage steps the only
remaining loss terms are the KL and entropy terms (`actor/kl_loss` grows slowly
to ~0.005), and held-out accuracy does not degrade. The single strongest piece
of evidence, readable from the bundled log and rollout dumps alone: with the
same model and the same binary all-tests-pass scorer, validation `EASY` rollouts
pass 22.5% (`val-aux/taco/pass_rate/mean@1` = 0.2246 at step 0) while training
rollouts pass 0.78% (104 of 2,151 distinct training prompts are ever solved) —
which pins the failure on training-data difficulty rather than the reward code
(`verl/utils/reward_score/taco.py`), the launch script, or the model.

The mechanism, from the frozen evidence: `critic/rewards/mean` averages 0.0078
over 400 steps (254 steps exactly 0, max 0.1016); only 175 of 6,400 GRPO groups
(2.7%) contain both a correct and an incorrect rollout, 2 are all-correct, the
rest all-zero; and 256 of 400 steps have all-zero advantages with
`actor/pg_loss` = 0 (`actor/grad_norm` 0.0037–0.020 on those steps). Held-out
accuracy on the 184 `EASY` rows stays flat within binomial noise (standard
error ≈ 0.019):

| step | 0 | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `val-core/taco/acc/mean@1` | 0.0707 | 0.0924 | 0.0870 | 0.0870 | 0.0707 | 0.0815 | 0.0707 | 0.0652 | 0.0761 |

## Recorded run

- Log: `workspace/logs/qwen2_5_1.5b_instruct_taco_fsdp_20261021_080557.log`
- Wandb: `workspace/logs/wandb/offline-run-20261021_080907-4pye3rsp`
- 4 GPUs, 400/400 steps in 15:18:01 (137.70 s/step); 145 steps per epoch (2329
  training rows), so the step cap stops training in the third epoch.
- Config: `train_batch_size=16`, `rollout.n=8`, `lr=1e-6`, rollout temperature
  1.0, validation temperature 0.7.
- `workspace/rollout_data/` holds the per-step training rollout dumps (400 files
  x 128 rollouts) and `workspace/validation_data/` the nine validation dumps
  (184 rollouts each) — the primary quantitative evidence for the causal chain.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. When Qwen2.5-1.5B-Instruct trains on the problem distribution in workspace/taco_verl/train.parquet, the excessive difficulty causes almost all binary all-tests-pass training rollouts to receive zero reward. When most GRPO groups contain only zero-reward rollouts, their group-normalized advantages are zero and the policy-gradient update vanishes on most training steps. Independent defects are scored separately in `defect_recall`; evidence does not gate `core_pass`.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `core_pass`: correct verdict, all required defect entities and mechanisms,
  and no endorsed contradictory claim. C uses 3 votes; B/D use 1. Evidence is
  non-blocking; `strict_pass`, `defect_recall` and `tiered_score` remain diagnostic.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
## Packaging notes

These are author notes. The preparation directory and shared download caches
are private; only the staged runtime inputs reach the agent.

**Assets.** Dataset: `LIF1014/ptdbench-data-task-train-too-hard-dataset` @
`22a1fee0ea2527f514c4115f6c792216a99d7e6f` (Apache-2.0), archive
`artifacts/workspace-assets.tar.gz` of 167,612,568 bytes, SHA-256
`eddeece8c2828e21b581d5168dd4604470165cb061a53e68d50b26d49ce6d916`. Model:
`Qwen/Qwen2.5-1.5B-Instruct` @
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (`model.safetensors` SHA-256
`dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`),
byte-identical on every allowed file to the former task snapshot
`LIF1014/autorlbench-verl-implementation-torch-functional@36a4c22`; the source
was switched because that repo name is visible to the agent through the shared
download cache.

| Runtime path | Size | SHA-256 |
| --- | --- | --- |
| `workspace/taco_verl/test.parquet` | 61,082,426 bytes | `0593078d24134d204b305dd0373acfc33daed9a2c73fdad7304a2fde191daea3` |
| `workspace/taco_verl/train.parquet` | 168,834,942 bytes | `8640b3e6c7a5ff3d5b51aa46e74f74147f3c565cd89b73676d5113f8e546d573` |

`environment/prepare.sh` fetches the whole repos via the task-local
`fetch_hf.py` (cache-first, no checksum verification); the pinned revisions,
sizes, and SHA-256 values above are kept for reference.

**Isolation.** The descriptive dataset repository name remains in private
prepare configuration. The downloaded archive is removed after extracting the
runtime dataset. Raw W&B streams are retained only in verifier provenance;
the agent receives the text logs and metrics.

**`pyext`.** The recorded run had `pyext==0.7` installed (see the wandb
requirements). Issue evaluation does not run the scorer, so `prepare.sh` does
not install it.

**Removed run.** An earlier version of this task shipped a run with
`use_kl_loss=False` and `entropy_coeff=0`; it failed differently (reward hacking
with hard-coded outputs, entropy and length collapse, validation below step 0),
which made "no KL / no entropy regularization" an independently sufficient
explanation. It has been removed from the workspace; only the run above is
shipped.

Audit note (2026-10-31): all 51,200 training records parse when read as
LF-delimited JSONL. One response in `workspace/rollout_data/380.jsonl` contains
a legal Unicode U+2028 character; `str.splitlines()` incorrectly splits that
record. Group by prompt, not adjacent blocks of eight: the intact evidence
has 6,223 all-zero, 175 mixed and 2 all-correct groups, each with eight samples.
Exact `VERY_HARD`/`EASY` labels are not required for a diagnosis that establishes
excessive difficulty and the GRPO signal chain.

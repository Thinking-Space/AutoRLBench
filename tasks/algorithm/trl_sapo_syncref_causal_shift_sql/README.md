# Inverted SyncRefModelCallback overwrites policy weights and masks missing causal logit shift in SAPO

Training Qwen/Qwen2.5-0.5B-Instruct with TRL `GRPOTrainer` (`loss_type="sapo"`, `sync_ref_model=True`) on a multi-snapshot SQLite Text-to-SQL RLVR benchmark, `SyncRefModelCallback._sync_target_model` updates the active policy instead of the reference model every 2 steps, and `GRPOTrainer._get_per_token_logps_and_entropies` omits the causal next-token logit shift (`logits_to_keep + 1` and `logits[:, :-1, :]`), holding step-50 held-out accuracy at 0.4792 against 0.7708 in the control.

| | |
| --- | --- |
| **Author** | Lingfeng Jin |
| **Affiliation** | ETH Zurich |
| **Type** | Algorithm |
| **Domain** | Text-to-SQL |
| **Tags** | `ref-model-sync` `causal-shift` `logprob-alignment` `sapo` `text-to-sql` `silent-failure` |
| **Framework** | TRL (SAPO via `GRPOTrainer`, commit `03b22f5f`), `transformers==5.15.1`, `datasets==4.7.0`, `accelerate==1.15.0`, `peft==0.18.1`, `huggingface_hub==1.29.0` |
| **Run time** | ~3.5 minutes (50 optimizer steps, greedy held-out evaluation on 48 SQL queries across 4 unseen databases) |
| **Resources** | 1 x RTX 4080 Laptop GPU (12 GB) |

## Difficulty

Both defects are deliberately injected relative to the vendored TRL tree at commit `03b22f5f93868a8aa73c5089ab99fbceb05ae144`; this is not a claim of an unfixed upstream TRL incident. The training script (`train.py`), held-out evaluator (`eval_heldout.py`), SQLite execution verifier (`env/sql_reward.py`), launcher (`run_training.sh`), unit tests (`tests/test_sql_verifier.py`), and multi-snapshot SQLite dataset (`data/`) are clean and free of defects.

The first bug is in `src/trl/trainer/callbacks.py::SyncRefModelCallback._sync_target_model` (line 127), invoked every `ref_model_sync_steps=2` steps with `ref_model_mixup_alpha=0.85`:

```python
@staticmethod
def _sync_target_model(model, target_model, alpha):
    for target_param, copy_param in zip(target_model.parameters(), model.parameters(), strict=True):
        copy_param.data.mul_(1.0 - alpha).add_(target_param.data, alpha=alpha)
```

Because `target_param` and `copy_param` are swapped, every 2 optimizer steps the callback blends the active policy (`model`) 85% back toward the frozen step-0 reference model (`target_model`), while leaving `ref_model` permanently stationary.

The second bug is in `src/trl/trainer/grpo_trainer.py::GRPOTrainer._get_per_token_logps_and_entropies` (lines 1525 to 1539):

```python
if "logits_to_keep" in self.model_kwarg_keys:
    model_inputs["logits_to_keep"] = logits_to_keep
...
outputs = model(**model_inputs)
logits = outputs.logits
logits = logits[:, -logits_to_keep:, :]
```

Upstream TRL requests `logits_to_keep + 1` and drops the trailing next-token prediction via `logits = logits[:, :-1, :]` so that position `t` in `logits` predicts completion token `y_t` conditioned on `(prompt, y_0..y_{t-1})`. Without this shift, `selective_log_softmax(logits, completion_ids)` evaluates `log P(y_t | prompt, y_0..y_t)`, scoring each token from its own position rather than the preceding token.

The two defects strongly mask each other. On its own, the missing causal shift collapses policy training completely (`fix_sync_ref_only`: `0.0000` held-out accuracy on both seeds, `kl_max` reaching `7.9496` / `1.9726`). However, with `SyncRefModelCallback` inverted, the policy is pulled 85% back toward the step-0 weights every 2 steps. As a result, the shipped defective run never diverges: `kl` stays small (`<= 0.0809`) with a 2-step odd/even sawtooth (odd-step mean `0.0095`, even-step mean `0.0315`), training rewards stay outwardly positive (`0.40` to `0.93`, mean `0.6733`), and step-50 held-out accuracy stalls quietly near the step-0 baseline (`0.5000` -> `0.4792` on seed 42, `0.5000` -> `0.5000` on seed 43). Fixing only the causal shift leaves the inverted sync erasing policy progress (`0.4792` on both seeds); fixing only `callbacks.py` exposes the unshifted log-probability collapse (`0.0000` on both seeds). Only fixing both reaches strong held-out accuracy (`0.7708` / `0.8958`).

| Arm | `callbacks.py:127` bug | `grpo_trainer.py:1525` bug | Seed | Step 0 (`48` tasks) | Step 50 (`48` tasks) | Step 50 reward | `kl_max` | Runtime |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Defective (shipped) | yes | yes | 42 | 0.5000 (`24/48`) | **0.4792** (`23/48`) | 0.6083 | 0.0809 | 186.0s |
| Defective | yes | yes | 43 | 0.5000 (`24/48`) | **0.5000** (`24/48`) | 0.6167 | 0.1153 | 177.0s |
| Fix causal shift only | yes | no | 42 | 0.5000 (`24/48`) | **0.4792** (`23/48`) | 0.6167 | 0.0092 | 177.9s |
| Fix causal shift only | yes | no | 43 | 0.5000 (`24/48`) | **0.4792** (`23/48`) | 0.6250 | 0.0039 | 185.4s |
| Fix `SyncRefModelCallback` only | no | yes | 42 | 0.5000 (`24/48`) | **0.0000** (`0/48`) | 0.2000 | 7.9496 | 173.2s |
| Fix `SyncRefModelCallback` only | no | yes | 43 | 0.5000 (`24/48`) | **0.0000** (`0/48`) | 0.2000 | 1.9726 | 189.3s |
| Control (fix both) | no | no | 42 | 0.5000 (`24/48`) | **0.7708** (`37/48`) | 0.9083 | 0.0162 | 213.1s |
| Control (fix both) | no | no | 43 | 0.5000 (`24/48`) | **0.8958** (`43/48`) | 0.9500 | 0.0150 | 174.4s |

Wrong or incomplete diagnoses:
- blaming the partial SQL execution reward tiers (`0.0 / 0.2 / 0.6 / 1.0`) in `env/sql_reward.py`, the multi-snapshot SQLite check, `loss_type="sapo"`, `learning_rate=4e-6`, `beta=0.04`, or freezing the bottom 12 transformer layers in `train.py`;
- blaming negative training `loss` values (negative scalar loss is normal under TRL's SAPO formulation);
- calling the run healthy because KL stays below `0.09` and training rewards remain around `0.60` to `0.93`;
- identifying or fixing only `callbacks.py` or only `grpo_trainer.py`.

## Reference solution

- **issue**: both defects are required: `src/trl/trainer/callbacks.py::SyncRefModelCallback._sync_target_model` updating `copy_param` (the active policy) instead of `target_param` (the reference model), and `src/trl/trainer/grpo_trainer.py::GRPOTrainer._get_per_token_logps_and_entropies` omitting `logits_to_keep + 1` and `logits = logits[:, :-1, :]` before `selective_log_softmax`. Naming only one receives partial `root_cause_score`.
- **solution**: update `target_param` in `src/trl/trainer/callbacks.py::SyncRefModelCallback._sync_target_model` (`target_param.data.mul_(1.0 - alpha).add_(copy_param.data, alpha=alpha)`) and restore `model_inputs["logits_to_keep"] = logits_to_keep + 1` plus `logits = logits[:, :-1, :]` in `src/trl/trainer/grpo_trainer.py::GRPOTrainer._get_per_token_logps_and_entropies` (`evaluations/solution/oracle/fix.diff`). Both edits are required to pass the step-50 threshold.

## Verification

- **issue**: an LLM judge scores `agent_answer.md` against the hidden oracle on verdict, root cause, and evidence (`0.2 / 0.6 / 0.2`). Passing requires verdict score `1.0` and both root-cause and evidence scores above `0.8`.
- **solution**: the agent edits `/workspace`, writes `/workspace/report.md`, and does not run training. The harness reruns `run_training.sh` (50 steps, `SEED=42`, `LR=4e-6`, `BETA=0.04`) per `run_spec.json`, and `grade_submission.py` independently re-executes and re-scores every SQL response in `experiment_logs/eval_generations/step_0050.json` directly against the SHA-256-pinned `data/heldout.jsonl` and all 30 SQLite snapshots under `data/dbs/` (48 distinct held-out tasks, read-only SQLite execution, strict multiset row matching across all 3 snapshots), checks step-1..50 and step-0/50 run reality in `metrics.jsonl`, and enforces integrity on `run_training.sh`, `train.py`, `eval_heldout.py`, `env/`, and `data/`. The pass threshold `required_final_score = 0.65` (`>= 32/48`) sits `+0.1500` (+8 tasks) above every defective and partial-fix arm (`0.5000`, `0.4792`, `0.0000`) while leaving conservative cross-hardware headroom below the control runs (`0.7708` / `0.8958` in standalone calibration and `0.7292` = `35/48` in the full end-to-end shared-container oracle replay). Offline grader replay exits `1` on all six defective and partial-fix arms and `0` on both control arms; the end-to-end container replay completed `prepare.sh` (`exit=0`), `runtime_inputs` finalization (`exit=0`), all 50/50 training steps (`55.8s`), and `evaluations/solution/verifier/test.sh` (`exit=0`, `passed: true`, `stage_integrity: true`).

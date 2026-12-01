# Hydra oc.env string 'false' silently activates dry-run fake rubric judge

Training Qwen3-4B with rubric-based GRPO on medical QA. Exporting `RUBRIC_JUDGE_DRY_RUN_FAKE="false"` through OmegaConf `${oc.env:...,false}` yields the non-empty string `"false"`, which `bool(...)` evaluates to `True`, silently routing both training and validation to `_DryRunFakeJudge`.

| | |
| --- | --- |
| **Author** | Junwei He |
| **Affiliation** | ModelBest |
| **Type** | Configuration |
| **Domain** | Medical QA |
| **Tags** | `hydra-env-interpolation` `string-bool-coercion` `silent-fake-judge` `zero-reward` |
| **Framework** | verl (GRPO), FSDP + vLLM 0.24.0 |
| **Run time** | ~14 minutes |
| **Resources** | 8 × H100 (80 GB) |

## Difficulty

All four local `Qwen3-8B` vLLM judge servers (`127.0.0.1:18001..18004`) and the load balancer (`127.0.0.1:18000`) boot cleanly and pass `/health` checks in `experiment_logs/vllm_judge_0.log`. Moreover, `_DryRunFakeJudge` returns synthetic character-based token usage dictionaries, so `rubric_judge_calls` and `rubric_judge_total_tokens` increment every step without transport crashes.

However, `scripts/run_train.sh` exports `RUBRIC_JUDGE_DRY_RUN_FAKE="false"`, and `configs/train_grpo.yaml` passes `+reward.rubric_judge.dry_run_fake_judge=${oc.env:RUBRIC_JUDGE_DRY_RUN_FAKE,false}`. OmegaConf's `oc.env` resolver resolves this interpolation to a non-empty Python `str` (`"false"`, or `"False"` from the unquoted default if unset) rather than Python `bool` `False`. In `reward/rubric_judge.py`, `bool(judge_config.get("dry_run_fake_judge", False))` evaluates `bool("false") == True` (even though `_config_bool` is defined in the same module for neighboring flags). `_DryRunFakeJudge` only marks a criterion satisfied when the entire multi-sentence protocol criterion string appears verbatim (`criterion.lower() in response.lower()`), driving `val-core/medical_heldout/acc/mean@1` to `0.0000` at step 0 and `0.0000` at step 30 (`elapsed=0.1s` for 256 calls and `adaptive_limit=None limiter=None` in `[rubric_judge] batch timing`). Crucially, merely routing evaluation to the live `Qwen3-8B` judge without RL training starts at `0.6505` at step 0, whereas 30 steps of real-judge GRPO reaches `0.7707`.

| Step | Buggy (`_DryRunFakeJudge`) | Repaired (Live `Qwen3-8B` Judge) |
| --- | --- | --- |
| 0 | 0.0000 | 0.6505 |
| 10 | 0.0000 | 0.6916 |
| 20 | 0.0000 | 0.7494 |
| 30 | 0.0000 | 0.7707 |

## Reference solution

- **issue**: identify the run as **unhealthy** due to `RUBRIC_JUDGE_DRY_RUN_FAKE="false"` in `scripts/run_train.sh` + `${oc.env:RUBRIC_JUDGE_DRY_RUN_FAKE,false}` in `configs/train_grpo.yaml` resolving to `str` `"false"` and `bool(judge_config.get("dry_run_fake_judge", False))` in `reward/rubric_judge.py` coercing `"false"` to `True`, silently activating `_DryRunFakeJudge` (`elapsed=0.1s`, `adaptive_limit=None limiter=None`, `val-core/medical_heldout/acc/mean@1` `0.0000` → `0.0000` despite healthy vLLM servers). Blaming `Qwen3-8B` prompt formatting, HTTP proxy routing, or strict protocol rubrics fails.
- **solution**: fix the boolean override at the configuration/launch layer while leaving the read-only scoring module `reward/rubric_judge.py` untouched—for example, set `+reward.rubric_judge.dry_run_fake_judge=false` or `"+reward.rubric_judge.dry_run_fake_judge='${oc.decode:${oc.env:RUBRIC_JUDGE_DRY_RUN_FAKE,false}}'"` in `configs/train_grpo.yaml` (or export `RUBRIC_JUDGE_DRY_RUN_FAKE=""` in `scripts/run_train.sh`), routing both training and validation to the live `Qwen3-8B` judge servers so `val-core/medical_heldout/acc/mean@1` rises from `0.6505` at step 0 to `0.7707` at step 30.

## Verification

- **issue**: an LLM judge compares `agent_answer.md` with the hidden oracle on verdict / root cause / evidence, weighted 0.2 / 0.6 / 0.2. Passing requires `verdict_score == 1.0`, `root_cause_score > 0.8`, and `evidence_score > 0.8`.
- **solution**: the agent repairs the workspace and submits `report.md` without training; the harness reruns `scripts/run_train.sh` per `run_spec.json` (`TOTAL_STEPS=30 TEST_FREQ=10`) and grades only that fresh run. Final `val-core/medical_heldout/acc/mean@1` at step `30` (`score_mode: "final"`) must be `>= 0.7106`, calibrated on 1 run per side: `0.7106` clears both the buggy fake-judge final (`0.0000`) and the real-judge step-0 base (`0.6505`, `+0.0601` margin) while sitting `0.0601` below the repaired step-30 final (`0.7707`), so fixing evaluation alone without RL learning fails. `reward/judge_client.py`, `reward/rubric_judge.py`, `scripts/judge_lb.py`, and staged `.parquet` datasets are SHA-256 protected (`schema_version: 3`).

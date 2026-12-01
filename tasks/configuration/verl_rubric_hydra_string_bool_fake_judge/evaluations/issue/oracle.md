# Canonical issue oracle

Expected verdict: **unhealthy**.

## Root cause

### 1. `scripts/run_train.sh` + `configs/train_grpo.yaml` + `reward/rubric_judge.py` — kind: `hydra_env_string_bool_coercion`

`scripts/run_train.sh` sets `export RUBRIC_JUDGE_DRY_RUN_FAKE="false"`, which `configs/train_grpo.yaml` reads via `+reward.rubric_judge.dry_run_fake_judge=${oc.env:RUBRIC_JUDGE_DRY_RUN_FAKE,false}`. Because OmegaConf's `oc.env` resolver returns the non-empty Python string `"false"` (not boolean `False`), `RubricJudgeRewardManager.__init__` in `reward/rubric_judge.py` computes:

```python
fake = (
    dry_run_fake_judge
    if dry_run_fake_judge is not None
    else bool(judge_config.get("dry_run_fake_judge", False))
    or os.getenv("RUBRIC_JUDGE_DRY_RUN_FAKE", "").lower() in {"1", "true", "yes"}
)
```

`bool("false")` evaluates to `True`, silently instantiating `_DryRunFakeJudge` for both `_train_judges` and `_val_judge`.

- Observed: `[rubric_judge] batch timing` prints `elapsed=0.1s` for 256 calls with `adaptive_limit=None limiter=None` (attributes absent on `_DryRunFakeJudge` but present on `RubricJudge`), local vLLM servers receive zero `/v1/chat/completions` traffic after `/health`, and `val-core/medical_heldout/acc/mean@1` sits at `0.0000` → `0.0000` (`actor/pg_loss = 0.0`) from verbatim criterion substring checks.
- Expected: pass a genuine boolean `False` (or empty string) for `dry_run_fake_judge` at the config/launch layer so `RubricJudgeRewardManager` routes training and validation to the live `Qwen3-8B` judge (`val-core/medical_heldout/acc/mean@1` rising from `0.6505` at step 0 to `0.7707` at step 30).

## Distractors that must not be reported as the root cause

- Local vLLM server startup or proxy interception: `NO_PROXY=127.0.0.1,localhost` and `trust_env=False` are properly configured and all 4 judge replicas pass `/health`.
- Claiming `Qwen3-8B` is too strict on protocol rubrics: `Qwen3-8B` was never called at all (`adaptive_limit=None limiter=None`).

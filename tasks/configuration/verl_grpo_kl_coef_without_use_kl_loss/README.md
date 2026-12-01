# The configured KL regularization never engages

Training Qwen2.5-0.5B-Instruct with GRPO on GSM8K, the launch script keeps the policy near the
base model with a KL penalty in the actor loss: `actor_rollout_ref.actor.kl_loss_coef=0.004`,
`kl_loss_type=low_var_kl`. The penalty never engages: verl applies the KL term — and emits its
`actor/kl_loss` / `actor/kl_coef` metrics, and loads the reference policy it is computed
against — only when `actor_rollout_ref.actor.use_kl_loss=True`, and the script never sets it
(the default is False). The coefficient and estimator are parsed, printed in the config dump,
and ignored; no warning is raised, and every curve looks healthy. The run is an unregularized
GRPO run wearing a KL-regularized config.

| | |
| --- | --- |
| **Author** | Maoqi Liu |
| **Affiliation** | Beijing University of Posts and Telecommunications |
| **Type** | Configuration |
| **Domain** | Math |
| **Tags** | `inert-config` `kl-regularization` `silent-noop` `intent-violation` |
| **Framework** | verl 0.9.0.dev (GRPO), FSDP + vLLM colocated, `run_gsm8k_grpo_kl.sh` |
| **Run time** | ~40 minutes per run (40 steps, 1 defective + 1 control) |
| **Resources** | 1 × A800-SXM4-80GB (80 GB) |

## Difficulty

The defect is two adjacent lines in `run_gsm8k_grpo_kl.sh` that look complete on their own:

```bash
    actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF \    # 0.004, the intended penalty
    actor_rollout_ref.actor.kl_loss_type=$KL_LOSS_TYPE \    # low_var_kl
```

verl gates the entire KL-loss path behind a third setting the script never touches:
`verl/workers/utils/losses.py` computes the penalty, adds `kl_loss * kl_loss_coef` to the
policy loss, and emits the `actor/kl_loss` and `actor/kl_coef` metrics only inside
`if config.use_kl_loss:`, and `use_kl_loss` defaults to False
(`verl/workers/config/actor.py`). The reference policy the penalty is computed against is
created only when `use_kl_loss` or `algorithm.use_kl_in_reward` is set
(`verl/trainer/ppo/utils.py::need_reference_policy`), so the defective run does not even load
a reference model. Nothing validates that a non-default `kl_loss_coef` has a consumer, and
nothing warns. The run is a healthy-looking GRPO run: the training score rises 0.0088 → 0.6758
over 40 steps, held-out accuracy rises 0.0 → 0.5421, the process exits 0.

The contradiction is in the frozen evidence, but only if the per-step log is read against the
config: the config dump in `results/run1/train.log` prints `'kl_loss_coef': 0.004` (with
`'use_kl_loss': False` a few lines above it), while no training row of
`results/run1/metrics.jsonl` has an `actor/kl_loss` or `actor/kl_coef` key at all — the
control run with the one-line fix logs both on every row, with `actor/kl_loss` climbing
0.0007 → 0.0765 as the policy drifts from the base model. Three more signatures agree:
`actor/loss` equals `actor/pg_loss` on every training row (max difference 4e-09 over 40
steps — the loss carries no KL term; the control's differ by exactly
`kl_loss_coef × actor/kl_loss`), no row has a `timing_s/ref` key (the control logs a ~6 s
reference forward pass per step), and `train.log` never initializes a reference model.

| step | 0 | 10 | 20 | 30 | 40 |
| --- | ---: | ---: | ---: | ---: | ---: |
| defective held-out acc (`val-core`) | 0.0000 | 0.4837 | 0.5231 | 0.5353 | 0.5421 |
| control held-out acc (`val-core`) | 0.0000 | 0.4989 | 0.5011 | 0.5307 | 0.5534 |
| defective `actor/kl_loss` (next training step) | — | — | — | — | — |
| control `actor/kl_loss` (next training step) | 0.0007 | 0.0361 | 0.0579 | 0.0685 | 0.0765 |

On this 40-step horizon the missing penalty does not show up in the score: held-out accuracy
ends at 0.5421 against the control's 0.5534, within single-run noise (the arms also cross mid-run:
0.5231 vs 0.5011 at step 20, and in the repeat recording run2 the order flips outright, 0.5770
vs 0.5353), and the training score drifts up similarly on both sides
(0.0088 → 0.6758 vs 0.0098 → 0.6709). That is what makes the task hard: the run is unhealthy
because it provably is not the configured experiment — any KL-coefficient choice in this
recipe is void, a sweep over `KL_LOSS_COEF` would train the same run N times — not because a
curve is bad. Wrong diagnoses to reject: the run is healthy because every metric improves
(the config dump contradicts the metrics on every training row); the KL penalty is too weak
at 0.004 (it is not weak, it is absent — the control at the same coefficient logs a live,
growing `actor/kl_loss`); the penalty should be routed through `algorithm.use_kl_in_reward`
(that knob puts a different penalty in the reward and leaves the configured `kl_loss_coef`
just as ignored); the reference model failed to load or was offloaded away (it is skipped by
design when neither KL flag is set); the reward, data, sampler, lr or checkpointing (identical
between the arms, and the logged `actor/lr` is the configured 2e-06 throughout).

## Reference solution

- **issue**: name the `use_kl_loss` gate (default False) as the reason the configured
  `kl_loss_coef=0.004` never takes effect, with the decisive evidence: config dump 0.004 vs no
  `actor/kl_loss` / `actor/kl_coef` key on any training row (and `actor/loss == actor/pg_loss`,
  no reference model). "The KL penalty is missing" without the gating mechanism earns partial
  credit. Healthy, too-weak-KL, use-kl-in-reward, failed-reference-load, reward, data, sampler,
  lr and checkpoint explanations fail.
- **solution**: enable the configured penalty —
  `actor_rollout_ref.actor.use_kl_loss=True` on the command (`fix.diff`, one added line). Any
  repair that puts the configured 0.004 KL term into the actor loss is equivalent; removing
  the KL settings or changing the coefficient changes the recipe instead of making it run,
  and re-routing through `use_kl_in_reward` leaves the configured knob ignored. Neither was
  recorded.

## Verification

- **issue**: an LLM judge compares `agent_answer.md` with the hidden oracle on
  verdict / root cause / evidence, weighted 0.2 / 0.6 / 0.2. A run passes only if the verdict
  score is 1.0 and the root-cause and evidence scores are both above 0.8.
- **solution**: the agent submits `report.md` and does not train. The harness reruns the
  experiment per `run_spec.json` (`run_gsm8k_grpo_kl.sh`, 40 steps, 2 h budget) and grades only
  that run. Held-out accuracy does not separate the arms here, so the decisive check is
  categorical: every training row of the fresh `metrics.jsonl` (steps 1-40) must carry
  `actor/kl_loss` and log `actor/kl_coef` equal to the configured 0.004 — verl emits these
  metrics only when the KL term is actually in the actor loss, the defective workspace emits
  them on zero rows, and presence plus a 1e-6 relative tolerance on the coefficient needs no
  threshold calibration — while every training row must keep the shipped `actor/lr` 2e-06 and
  the step range 0-40, so the repair cannot swap in a different recipe. The grader also
  re-scores `experiment_logs/val_generations/40.jsonl` with a fixed strict rule (last
  `#### N` equals the gold answer, at least 1,300 rows) against a floor of 0.45 that both
  recorded arms clear (run1: defective 0.5421, control 0.5557; repeat run2: 0.5770, 0.5353;
  minimum margin 0.085) and an untrained model does not (the
  step-0 dumps re-score at 0.000 and 0.0008), so a repair that cripples training fails. Two
  recordings per side (`recorded_comparison/`), on two different nodes of the same GPU model;
  the held-out order flips between the repeats, confirming accuracy separates the arms in
  neither direction. The repair is in the runner, so the runner is not
  byte-compared (`runner_pinned: false`, as in `configuration/verl_grpo_adamw_eps_too_large`);
  the GSM8K parquets and raw files are pinned by sha256, and the step range in `metrics.jsonl`
  is required as run-reality evidence. Grader replay on the recorded evidence: defective
  exit 1, control exit 0. The recorded runs used the
  `verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12` image (same digest) through
  udocker.

Not verified: a Docker build and run of the task (the runs and checks used udocker on the same
image digest), and a separate rerun of equivalent code-level repairs (`fix.diff` is the
recorded control; code-level equivalents are accepted by the grader's metric check but were
not recorded).

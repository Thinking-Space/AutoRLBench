# Recorded runs

Both arms ran once, with seed 42, on one node with 4 × H100 SXM5, in an Apptainer image built with `apptainer build <sif> docker://verlai/verl@sha256:b867883b0dd011363e69ab2ab344922a28c5bd0409e2a324e3ee70fb27ca7543` (the declared image), with accelerate 1.13.0 from `environment/prepare.sh` and the environment of `run_spec.json`. The launcher also appended the Hydra override `ray_kwargs.ray_init.num_cpus=384` (the host's CPU count), which `run_spec.json` does not set; the startup rerun without it reproduces the same step-1 sequence lengths and the same symptom. `workspace/verl` is volcengine/verl tag v0.8.0 (commit 7aed6b230776f963fa09509c10d9c3a767d1102c) without changes. They share the launch script, overrides, data and GPU count; only `verl/workers/rollout/vllm_rollout/utils.py` differs, by `fix.diff`.

| Arm | Code | Run dir | Steps | Held-out acc (steps 0 / 5 / 10) | Mean response length | Clip ratio | Wall time |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| defective | workspace as shipped | `workspace/results/grpo_gsm8k` | 10 | 0.000 / 0.000 / 0.000 | 1024 at every step | 1.000 at every step | about 60 min |
| control | workspace + `fix.diff` | `evaluations/issue/reference/control` | 10 | 0.906 / 0.916 / 0.922 | 215 to 273 | 0 to 0.043 | about 71 min |

Training reward (`critic/score/mean`) is 0.000 at every step of the defective run and 0.83 to 0.97 in the control. In the defective run `actor/pg_loss`, `actor/grad_norm` and `critic/advantages/max` are 0 at every step; in the control they are nonzero. `timing_s/update_weights` is about 3 s per step in both arms.

## Shipped subset

Both run directories keep `train.log`, `metrics.jsonl`, `data_prep.log`, the offline W&B `files/` and `logs/`, rollouts 1, 5 and 10, and the first 200 of the 1,319 rows of each validation dump (steps 0, 5 and 10). `evaluations/issue/verifier/provenance/source_manifest.json` (defective run) and `control/source_manifest.json` (control run) list the dropped files, the thinned files with the sha256 of the full originals, and every label and path rewrite.

## Observation, not verified

The defective run's greedy validation outputs at step 0 and step 10 are identical for 613 of 1,319 questions (595 between steps 0 and 5), although the actor received no update in between. This is consistent with the routed expert weights holding whatever the engine's memory contains after each wake-up rather than a fixed value, but the runs do not prove it.

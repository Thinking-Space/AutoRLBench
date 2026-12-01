# Recorded runs

Both runs ran once, with seed 42, on one node with 2 × H100 SXM5, in an Apptainer image built with `apptainer build <sif> docker://verlai/verl@sha256:b867883b0dd011363e69ab2ab344922a28c5bd0409e2a324e3ee70fb27ca7543` (the declared image), with accelerate 1.13.0 from `environment/prepare.sh` and the environment of `run_spec.json`. The launcher also appended the Hydra override `ray_kwargs.ray_init.num_cpus=<host CPU count>`, which `run_spec.json` does not set. `workspace/verl` is verl-project/verl tag v0.9.1 with one change in `verl/workers/rollout/vllm_rollout/vllm_async_server.py::_apply_quantization`, shared by both runs (layer count from `get_text_config()`, and the Qwen3.5 modules kept in bf16). The two runs share the launch script, overrides, data and GPU count; only `verl/utils/vllm/vllm_quant_utils.py` differs, by `fix.diff`.

| Run | Code | Run dir | Steps | Held-out acc (steps 0 / 5 / 10) | Mean response length | Clip ratio | Wall time |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| defective | workspace as shipped | `workspace/results/grpo_gsm8k` | 10 | 0.000 / 0.000 / 0.000 | 1024 at every step | 1.000 at every step | about 61 min |
| control | workspace + `fix.diff` | `evaluations/issue/reference/control` | 10 | 0.864 / 0.877 / 0.897 | 342 to 426 | 0.004 to 0.086 | about 43 min |

Training reward (`critic/score/mean`) is 0.000 at every step of the defective run and 0.77 to 0.93 in the control. In the defective run `critic/advantages/max`, `critic/advantages/min`, `actor/pg_loss` and `actor/grad_norm` are 0 at every step; in the control they are nonzero. `timing_s/update_weights` is 0.7 to 1.9 s per step in both runs. A training step takes about 277 s in the defective run and about 178 s in the control; the defective step is longer because every response runs to the 1,024-token limit.

Every one of the defective run's 6,517 recorded outputs (three validation dumps of 1,319 rows and ten rollout dumps of 256 rows) consists of newline characters only.

## Shipped subset

Both run directories keep `train.log`, `metrics.jsonl`, `data_prep.log`, the offline W&B `files/` and `logs/`, rollouts 1, 5 and 10, and the first 200 of the 1,319 rows of each validation dump (steps 0, 5 and 10). `evaluations/issue/verifier/provenance/source_manifest.json` (defective run) and `control/source_manifest.json` (control run) list the dropped files, the thinned files with the sha256 of the full originals, and every label and path rewrite.

## Scale probe

`scale_probe/fp8_scale_probe.py` runs the defective sync outside the trainer and reads the values the FP8 layers hold. It ran once on one H100 in the declared image with `workspace/verl`: seed 0, in-process vLLM, `load_format=dummy`, sleep mode on, eager mode with torch.compile off. It runs three rounds of sleep(level=2), wake_up(weights), weight sync and wake_up(kv_cache), two with the shipped lookup and one with names mapped as in `fix.diff`. Its output is in `scale_probe/probe_output.txt`.

- After the dummy start, all 217,600 block scales of the 128 FP8 linear layers are 2.4e-7. After each level-2 sleep and wake-up, every scale and every FP8 weight reads 0.
- The shipped sync marks none of the 723 synced names as FP8. The FP8 weights receive the bf16 values cast to FP8 (mean absolute value 0.0084), every scale stays 0, and the FP8 layers of decoder layers 0 and 3 output exactly 0.
- The residual stream entering the final norm equals the embedding of the last prompt token (cosine similarity 1.0). Because `lm_head` is `embed_tokens`, the embedding alone predicts the input token for 99.1% of 2,000 random tokens. For the last prompt token, `\n\n` (id 271), the next candidate's log-probability is -28.5, and sampling at temperature 1.0 and greedy decoding both emit id 271 at every step with log-probability 0.0.
- With mapped names, 200 synced names are marked FP8, the scales range from 4.9e-5 to 1.5e-3, and the engine answers the prompt normally.

## Pre-experiment

Before the full runs, the defective and control code each ran 2 steps with the same code, configuration and seed; their `metrics.jsonl` files are in `pre_experiment/defective/` and `pre_experiment/control/`. Held-out accuracy at step 0 was 0.000 (defective) and 0.857 (control), and 0.000 and 0.865 at step 2. The control's step-0 accuracy in the full run is 0.864, so the step-0 value varies by about 0.007 between runs with the same seed.

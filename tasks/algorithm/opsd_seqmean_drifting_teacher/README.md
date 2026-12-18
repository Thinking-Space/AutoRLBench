# OPSD preference judge develops output-length collapse

Qwen3.5-4B trains with sampled-token OPSD on HelpSteer3 preference pairs; output length approaches the 4096-token cap despite finite updates and decreasing surrogate loss.

| | |
| --- | --- |
| **Author** | Le Liu |
| **Affiliation** | Beijing Jiaotong University |
| **Type** | Algorithm |
| **Domain** | General preference judging |
| **Tags** | `output-length-collapse` `self-distillation` `token-weighting` |
| **Framework** | TRL 0.27.0, vLLM 0.24.0, torch 2.11.0+cu130, Transformers 5.5.3, PEFT 0.19.1 |
| **Run time** | 1 h 58 min (20 updates and five held-out probes) |
| **Resources** | 1 × RTX 4080 SUPER (32 GiB), 12 CPU cores, 62 GiB RAM |

## Difficulty

The sampled-token importance-ratio loss and privileged teacher share one BF16 base with FP32 LoRA. Training completes normally. The agent must distinguish a stationary target from a no-gradient forward pass, and trace the effective normalization across microbatch size 1 and eight accumulated rows with unequal lengths.

| Measured outcome | Supplied run | Joint-repair control |
| --- | ---: | ---: |
| Mean completion tokens, updates 11–20 | 3958.225 | 2148.750 |
| Length-truncated completions, updates 11–20 | 67/80 (83.75%) | 2/80 (2.50%) |
| Held-out mean tokens at update 0 | 2080.969 | 2080.969 |
| Held-out mean tokens at update 20 | 3866.313 | 2016.844 |
| Held-out truncation at update 20 | 28/32 (87.50%) | 1/32 (3.125%) |

Each arm is one seed-42 run: 20 updates × 8 pairs, with one student completion per pair. The same 32 held-out prompts are sampled at updates 0/5/10/15/20. There are no single-factor ablations or variance estimates. Learning rate 5e-5, the 4096-token cap, truncation participation, parser guards, input order, request seeds and runtime are shared. Smaller loss, the high learning rate, parser failures, or merely hitting the cap do not by themselves identify the defect; the independent generation curve is decisive.

## Reference solution

- **issue**: identify equal averaging of per-sequence token means in `OPSDTrainer.compute_loss` and the evolving current-adapter teacher in `RolloutCoordinator.prepare_window`. The recorded joint repair uses the full window token denominator and disables the teacher adapter while retaining privileged context. Partial attribution receives partial root-cause credit; the pair supports the joint effect rather than either factor's independent necessity.

The solution tier grades stability after 20 complete updates. Initial health is insufficient: a final-step completion gate, original-input checks and nonzero update evidence are required independently of metric thresholds.

- **solution**: repair the window token denominator and teacher scoring context. The private oracle includes the minimal two-file patch; the evaluator permits equivalent local arithmetic while preserving the surrounding experiment.

## Verification

- **issue**: the canonical LLM judge compares `agent_answer.md` with the hidden oracle, with verdict/root-cause/evidence weights 0.2/0.6/0.2. Its pass gate requires `verdict_score=1`, `root_cause_score>0.8` and `evidence_score>0.8`; a weighted total alone cannot pass. No training is required of the diagnosis agent.

The source retains the 20-update experiment. `run_spec.json` launches it; an author startup check can set `OPSD_STARTUP_CHECK=1` to stop after two real updates while retaining the original model, batch, inputs, optimizer and update-0 probe. The control passed the frozen late/own-early length bound of 1.3 with a ratio of 1.04724, and the 15% truncation bound with 2.50%. These margins describe one run per side, not variance.

- **solution**: the agent submits `report.md` without launching training. The harness reruns `bash launch.sh` for 20 updates and all 5 probes, then grades only fresh logs. Pass requires updates 11–20 truncation ≤15% and mean length ≤1.3 times the run's own updates 1–5, plus final held-out truncation ≤15% and mean length ≤1.3 times step 0. Initial or startup health cannot pass. Original data, recipe, protected source, adapter progression and finite nonzero updates are verified. The control clears training truncation by 12.5 percentage points and the length ratio by 0.25276; the supplied run misses truncation by 68.75 points. Calibration is one run per side, not variance.

The recorded runs use the [maintainer-approved AutoDL package-alignment route](https://github.com/Thinking-Space/AutoRLBench/issues/132#issuecomment-7296569734), rather than literal execution of the declared shared image. Preparation verifies 13 core package versions and stages pinned task-local dependencies; it does not change the base environment. `build-sources.sh` was not run: training uses SDPA and FLA, with vLLM's bundled attention backend. Standalone flash-attn is absent. Environment comparisons and `pip freeze` / `pip check` receipts are retained privately.

Allow at least 20 GiB of storage beyond the installed environment for the model cache, detached runtime inputs and logs. Each retained rerun workspace adds about 9 GiB; repeated author checks should account for these model copies.

The packaged startup completed two real updates and exited 0 without a timeout. Offline verifier replay rejects the supplied run and accepts the joint-repair control. A complete 20-update run of the portable package and a live LLM-judge call have not been repeated. Submission review remains **NOT READY** until actual agent filesystem and network denial tests are recorded; AutoDL rejects the required namespace preflight. This is separate from the completed training and repair evidence.

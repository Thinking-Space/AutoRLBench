# GRPO batch shuffle skips 1D advantages while double length normalization suppresses policy gradients

Training Qwen/Qwen2.5-0.5B-Instruct with TRL GRPO and LoRA on a deterministic multi-turn order-accounting tool-use dataset, `shuffle_sequence_dict` leaves the 1D `advantages` tensor unpermuted while shuffling 2D rollout tensors, and `GRPOTrainer._compute_loss` divides the clipped policy loss by sequence length a second time before adding KL, holding step-30 held-out accuracy at 0.5391 against 0.9922 in the control.

| | |
| --- | --- |
| **Author** | Lingfeng Jin |
| **Affiliation** | ETH Zurich |
| **Type** | Algorithm |
| **Domain** | Tool Use |
| **Tags** | `advantage-misalignment` `loss-normalization` `kl-dominance` `tool-use` `silent-failure` |
| **Framework** | TRL (GRPO, commit `03b22f5f`), `transformers==5.15.1`, `datasets==4.7.0`, `accelerate==1.15.0`, `peft==0.18.1`, `huggingface_hub==1.29.0` |
| **Run time** | ~7 minutes (30 optimizer steps, `EVAL_EVERY=6`, 128 held-out orders) |
| **Resources** | 1 × RTX 4080 Laptop GPU (12 GB) |

## Difficulty

Both defects are deliberately injected relative to the vendored TRL tree at commit `03b22f5f93868a8aa73c5089ab99fbceb05ae144`; this is not a claim of an unfixed upstream TRL incident. The training script (`train.py`), dataset helpers (`env_tools.py`), launcher (`run_training.sh`), and synthetic dataset (`data/`) are clean and use TRL's native `GRPOTrainer(..., tools=[lookup_order])` loop.

The first bug is in `src/trl/trainer/utils.py::shuffle_sequence_dict` (line 974), called from `GRPOTrainer._prepare_inputs` (line 1601) before splitting the generation batch across `steps_per_generation=2`:

```python
if isinstance(v, torch.Tensor) and v.ndim <= 1:
    return v
if isinstance(v, torch.Tensor):
    return v[permutation]
```

Every 2D sequence tensor (`prompt_ids`, `prompt_mask`, `completion_ids`, `completion_mask`, `tool_mask`, `ref_per_token_logps`) is permuted together, so KL, entropy, clipping, and tool metrics remain internally consistent. The 1D `advantages` tensor `(B,)` is skipped and stays in its original order, assigning rollouts another trajectory's advantage.

On its own, that misassignment makes the policy drift or destabilize (`0.2266` on seed 42, `kl_max` up to `1.0323` on seed 43). A second bug in `src/trl/trainer/grpo_trainer.py::GRPOTrainer._compute_loss` (line 3214) hides that collapse:

```python
per_token_loss = -torch.min(per_token_loss1, per_token_loss2) / mask.sum(-1, keepdim=True).clamp(min=1.0)
```

`self.beta * per_token_kl` is added at line 3244 without this factor, and `loss_type="grpo"` divides the combined sequence sum by `mask.sum(-1).clamp(min=1.0)` again at line 3248. For typical ~56-token completions, the policy gradient is scaled down by ~56x relative to `beta=0.04` KL regularization. The uneven `1 / L_i` weighting also produces negative losses on 6 steps (for example `-0.001904` at step 19), even though standard on-policy GRPO with `num_iterations=1` has zero scalar policy loss and non-negative `beta * kl`. With both defects active, KL stays bounded (`<= 0.1008`), tool calling stays at 100%, and aggregate accuracy stays near baseline (`0.5625` -> `0.5391` on seed 42, while `net_margin` drops from `23/33` to `2/33`). Fixing only `utils.py` leaves accuracy stalled at `0.6172` / `0.4531`; fixing only `grpo_trainer.py` exposes the unshuffled advantages.

| Arm | `utils.py:974` bug | `grpo_trainer.py:3211` bug | Seed | Step 0 | Step 6 | Step 12 | Step 18 | Step 24 | Step 30 (`128` orders) | `kl_max` | Runtime |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Defective (shipped) | yes | yes | 42 | 0.5625 | 0.5859 | 0.4375 | 0.3906 | 0.4844 | **0.5391** (`69/128`) | 0.1008 | 420.2s |
| Defective | yes | yes | 43 | 0.5625 | 0.2266 | 0.2812 | 0.3906 | 0.4297 | **0.4922** (`63/128`) | 0.0683 | 413.0s |
| Fix `_compute_loss` only | yes | no | 42 | 0.5625 | 0.4922 | 0.4844 | 0.3047 | 0.1172 | **0.2266** (`29/128`) | 0.4660 | 236.7s |
| Fix `_compute_loss` only | yes | no | 43 | 0.5625 | 0.6562 | 0.8438 | 0.7344 | 0.7500 | **0.8516** (`109/128`) | 1.0323 | 349.2s |
| Fix `shuffle_sequence_dict` only | no | yes | 42 | 0.5625 | 0.6172 | 0.6562 | 0.4609 | 0.4141 | **0.6172** (`79/128`) | 0.0445 | 260.2s |
| Fix `shuffle_sequence_dict` only | no | yes | 43 | 0.5625 | 0.4453 | 0.6328 | 0.5156 | 0.4922 | **0.4531** (`58/128`) | 0.2066 | 321.7s |
| Control (fix both) | no | no | 42 | 0.5625 | 0.6328 | 0.7422 | 0.9844 | 0.9766 | **0.9922** (`127/128`) | 0.1962 | 332.4s |
| Control (fix both) | no | no | 43 | 0.5625 | 0.9531 | 0.9453 | 0.9844 | 0.9844 | **0.9844** (`126/128`) | 0.1262 | 268.0s |

Wrong or incomplete diagnoses:
- blaming the partial shaping rewards (`0.1` / `0.2`) in `order_accuracy_reward`, `lr=5e-5`, `beta=0.04`, `max_tool_calling_iterations=2`, or `mask_truncated_completions=False`;
- calling the run healthy because tool validity is 100%, KL stays low, and step-30 accuracy is close to step 0;
- identifying or fixing only one of the two TRL bugs.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. When GRPOTrainer._prepare_inputs shuffles a generation batch containing 1D advantages and 2D rollout tensors, skipping tensors with ndim <= 1 leaves advantages unpermuted while the 2D tensors receive the shared permutation, assigning advantages to the wrong trajectories. With loss_type=grpo and beta greater than zero, dividing the clipped policy loss by each completion's masked length before KL addition and then applying GRPO's sequence-length reduction divides the policy contribution by completion length relative to the KL contribution. All independent defects must be diagnosed; evidence does not gate the Issue pass.
- **solution**: change `v.ndim <= 1` to `v.ndim == 0` in `src/trl/trainer/utils.py::shuffle_sequence_dict` (line 974) and remove `/ mask.sum(-1, keepdim=True).clamp(min=1.0)` from line 3214 in `src/trl/trainer/grpo_trainer.py::GRPOTrainer._compute_loss` (`evaluations/solution/oracle/fix.diff`). Both edits are required to pass the step-30 threshold.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. Mechanism and negative checks use 3 votes;
  entity extraction and evidence use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
- **solution**: the agent edits `/workspace`, writes `/workspace/report.md`, and does not run training. The harness reruns `run_training.sh` (30 steps, `EVAL_LIMIT=128`, `SEED=42`) per `run_spec.json`, and `grade_submission.py` re-scores `experiment_logs/eval_generations/step_0030.jsonl` directly against the SHA-256-pinned `data/eval.jsonl` and `data/catalog.json` (128 distinct held-out orders, valid tool result match, exact `#### <integer>` match), checks step-0..30 run reality in `metrics.jsonl`, and enforces integrity on `run_training.sh`, `train.py`, `env_tools.py`, and `data/`. The pass threshold `required_final_score = 0.796875` (`>= 102/128`) is calibrated on the evaluation fleet, not the author's hardware: the author's original `0.92` (RTX 4080 controls `0.9922` / `0.9844`, [reference/platform_replay_finding.json](reference/platform_replay_finding.json)) was unreachable on h800 replay hardware, where two independent functionally complete repairs both converge deterministically to `0.8047` (`103/128`) while nine independent loss-only partial repairs all land at `0.3203` (`41/128`); the recalibrated threshold sits one row below the complete-fix outcome and 61 rows above the partial-repair outcome. Offline grader replay exits `1` on all partial and defective arms and `0` on both complete-fix arms. End-to-end `python3 -m autorlbench rerun tasks/algorithm/trl_grpo_shuffle_length_norm_tooluse --backend local` inside the declared shared image completed `prepare.sh` (`exit=0`) and all 30/30 training steps (`exit=0`, `passed: true`, `timed_out: false`).

A 15-config live issue round ran on 2026-12-02 (14 trials recorded; one relay-channel outage) and was re-judged on 2026-12-03 after the oracle's evidence section was split into nine atomic, phrasing-softened items, so that failing requires genuinely missing key evidence rather than wording. The verdict was correct in 14/14. One trial passed: `0.978` (verdict `1.0`, both root causes, evidence `8/9` — missing only the training-rollout exact-fraction stat). Three more named both root causes but missed key evidence, chiefly the negative-loss signature: `0.956` (evidence `7/9`), `0.911`, `0.889`. Four found exactly one root cause and five found neither. A same-day 15-config solution round (13 recorded) replayed on h800: under the recalibrated threshold the two complete repairs pass (`0.8047` each) and every partial repair fails (`0.3203` or below).

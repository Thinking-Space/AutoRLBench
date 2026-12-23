/*
 * Public task index. Each id is the task path under tasks/ in the repository.
 * Hand-maintained display layer over the task.toml metadata: `family` is the
 * category (task.toml `type`, capitalized), `domain` is the scenario
 * (task.toml `domain`, the README table's Domain row); `brief` and `issue`
 * are hand-written. Other fields mirror task.toml with display simplifications.
 */
window.AUTORLBENCH_TASKS = [
  {
    "id": "reward/slime_retool_length_reward_bonus",
    "title": "Length bonus reward hack",
    "family": "Reward",
    "domain": "Math",
    "tags": [
      "slime",
      "grpo",
      "reward-hacking",
      "length-bonus",
      "tool-call-parsing",
      "aime"
    ],
    "model": "Qwen3-4B",
    "dataset": "DAPO-Math-17k (RL) + ReTool-SFT (SFT)",
    "framework": "slime",
    "image": "slime-v0.3.2",
    "created": "2026-08-19",
    "license": "Apache-2.0",
    "brief": "A length bonus in the reward and a tool-call key mismatch make GRPO reward longer answers instead of correct tool use.",
    "issue": "Training Qwen3-4B with GRPO on DAPO-Math-17k (ReTool SFT warm-up). Two defects sit in examples/retool/generate_with_retool.py: reward_func adds an unconditional length bonus (5 * min(response_length / rollout_max_response_len, 1.0)) on top of the exact-match score, and the tool-call parser reads the \"parameters\" key while the chat template instructs {\"name\": ..., \"arguments\": ...}, so template-conforming code-interpreter calls carry no code and never execute. Logged eval/aime rises from +0.356 to +3.014, outside the healthy shaped-reward band [-1, 1], while eval response length grows from ~3.9k to 12.4k tokens, truncation from ~0.8% to 47.3%, and the decontaminated held-out score stays at about -0.77, bounding exact-match accuracy at ~11.6%."
  },
  {
    "id": "infrastructure/qwen3vl_geo3k",
    "title": "Flat image positions from a raw AutoProcessor",
    "family": "Infrastructure",
    "domain": "Math",
    "tags": [
      "verl",
      "grpo",
      "qwen3-vl",
      "geometry3k"
    ],
    "model": "Qwen/Qwen3-VL-8B-Instruct",
    "dataset": "geometry3k (2101 train / 601 held-out)",
    "framework": "verl",
    "image": "verl-qwen3vl-cu130",
    "created": "2026-10-22",
    "license": "Apache-2.0",
    "brief": "Image position ids are computed outside the processor, skewing training.",
    "issue": "Training Qwen3-VL-8B-Instruct with GRPO on geometry3k. A raw AutoProcessor is used instead of the model's preprocessor, so image position ids come out flat and the KL against the reference model is an order of magnitude too high."
  },
  {
    "id": "algorithm/verl_policy_loss_padded_mask_only",
    "title": "Padded custom GRPO objective: mask-only repair",
    "family": "Algorithm",
    "domain": "Math",
    "tags": [
      "verl",
      "grpo",
      "recorded-run",
      "container-validation-pending",
      "issue-only"
    ],
    "model": "Qwen/Qwen3-1.7B",
    "dataset": "DAPO-Math-17k original 1,791,700 rows (no dedup); AIME24/25 30 questions each",
    "framework": "verl v0.6.1 / GRPO",
    "image": "verl-v061-grpo",
    "created": "2026-11-02",
    "license": "Apache-2.0",
    "brief": "A custom GRPO objective sums masked token losses per response and averages over responses — a coherent, correctly masked objective, but not the standard token-mean target this benchmark declares.",
    "issue": "Training Qwen3-1.7B with GRPO on DAPO-Math-17k (150 steps, batch 512, mini 32, rollout 8). The registered luspo_token loss computes loss = (per_token_loss * mask).sum(-1).mean() — sequence-sum-then-average instead of token-mean aggregation — and omits native dual clipping; recorded_config.yaml also sets use_remove_padding: false where the shared repaired reference runs true. Training reward still rises (0.095 at step 1, peak 0.328 at step 46, 0.247 at step 150) but actor/grad_norm reaches 1.5e8 and AIME24/25 mean@32 at step 150 is 0.057 versus 0.144 for the repaired reference."
  },
  {
    "id": "data/verl_taco_wrong_expected_output",
    "title": "Native wrong expected outputs in the training labels silence correct solutions",
    "family": "Data",
    "domain": "Code",
    "tags": [
      "verl",
      "grpo",
      "taco",
      "label-noise",
      "false-negative",
      "data-quality"
    ],
    "model": "Qwen3-4B-Instruct-2507",
    "dataset": "TACO train mix (~1,380 rows, ~40% natively wrong-expected-output dirty pool, ~828 verified-clean) / TACO-verified EASY 184-row held-out",
    "framework": "verl / GRPO",
    "image": "verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12",
    "created": "2026-11-06",
    "license": "MIT",
    "brief": "About 40% of the TACO training rows are problems whose expected outputs are natively wrong, so a correctly solved rollout still scores 0 and GRPO teaches the model to discard correct algorithms for those problems.",
    "issue": "Training Qwen3-4B-Instruct-2507 with GRPO on a matched TACO difficulty mix. The problems' own bundled solutions agree on outputs that still fail their own tests; under the binary all-tests-pass reward, a rollout that solves such a problem correctly is scored 0. Training reward stays pinned below the clean baseline scaled by the clean fraction, the correct-but-scored-0 rate persists instead of vanishing, and held-out accuracy regresses instead of improving."
  },
  {
    "id": "infrastructure/verl_fsdp_bf16_master_weights",
    "title": "bf16 master weights round away AdamW updates",
    "family": "Infrastructure",
    "domain": "Math",
    "tags": [
      "verl",
      "grpo",
      "gsm8k",
      "mixed-precision",
      "bf16",
      "update-underflow",
      "slow-learning"
    ],
    "model": "Qwen2.5-0.5B-Instruct",
    "dataset": "GSM8K",
    "framework": "verl / GRPO with FSDP",
    "image": "verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12",
    "created": "2026-11-14",
    "license": "Apache-2.0",
    "brief": "The launcher sets the FSDP actor to bf16, so parameters and AdamW state round away lr-sized updates; learning is 5-13x slower on KL and ends 9 points below the fp32 control.",
    "issue": "Training Qwen2.5-0.5B-Instruct with GRPO on GSM8K, the launcher sets the FSDP actor's model_dtype to bf16, so parameters and AdamW state are bf16 and lr-sized updates round away for most weights. The KL to the reference grows 5-13x more slowly and held-out accuracy ends at 0.4655 against 0.5580."
  },
  {
    "id": "infrastructure/verl_agent_loop_response_position_restart",
    "title": "Response position ids restart at zero: the actor scores rollouts in a view vLLM never sampled",
    "family": "Infrastructure",
    "domain": "Math",
    "tags": [
      "verl",
      "grpo",
      "gsm8k",
      "position-ids",
      "rope",
      "train-inference-mismatch"
    ],
    "model": "Qwen2.5-0.5B-Instruct",
    "dataset": "GSM8K",
    "framework": "verl / GRPO with agent loop",
    "image": "verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12",
    "created": "2026-11-16",
    "license": "Apache-2.0",
    "brief": "The agent loop numbers response tokens from 0 instead of continuing after the prompt; the actor scores every rollout in a view vLLM never sampled.",
    "issue": "Training Qwen2.5-0.5B-Instruct with GRPO on GSM8K, the agent loop numbers response tokens from 0 instead of continuing after the prompt. vLLM samples with correct positions, but the actor and the reference score every rollout with the response laid over the prompt in RoPE position space. Training reward still climbs and nothing errors; held-out accuracy ends at 0.4776 against 0.5580."
  },
  {
    "id": "infrastructure/verl_fsdp_microbatch_grad_reset",
    "title": "Gradient reset inside the micro-batch loop keeps 1/8 of every mini-batch",
    "family": "Infrastructure",
    "domain": "Math",
    "tags": [
      "verl",
      "grpo",
      "gsm8k",
      "gradient-accumulation",
      "fsdp",
      "noisy-updates",
      "issue-only"
    ],
    "model": "Qwen2.5-0.5B-Instruct",
    "dataset": "GSM8K",
    "framework": "verl / GRPO with FSDP",
    "image": "verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12",
    "created": "2026-11-16",
    "license": "Apache-2.0",
    "brief": "FSDP clears gradients before every micro-batch's backward, so only the last of 8 micro-batches reaches the optimizer.",
    "issue": "Training Qwen2.5-0.5B-Instruct with GRPO on GSM8K, verl's FSDP engine clears gradients before every micro-batch's backward, so only the last of 8 micro-batches reaches the optimizer. AdamW still takes full-size steps, so the policy drifts like a healthy run, but along a direction estimated from 4 prompt groups. Training reward rises; held-out accuracy ends below its starting value (0.4511 vs 0.4610) against 0.5580 for the same recipe."
  },
  {
    "id": "algorithm/verl_old_log_prob_from_reference",
    "title": "Old log-probs computed by the reference model pin GRPO to the base model",
    "family": "Algorithm",
    "domain": "Math",
    "tags": [
      "ppo-ratio",
      "old-log-prob",
      "reference-policy",
      "silent-stall",
      "issue-only"
    ],
    "model": "Qwen2.5-0.5B-Instruct",
    "dataset": "GSM8K",
    "framework": "verl 0.8.0 / GRPO with FSDP and colocated vLLM",
    "image": "verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12",
    "created": "2026-11-18",
    "license": "Apache-2.0",
    "brief": "The trainer recomputes the PPO \"old\" log-probs with the frozen reference model instead of the actor, so the clip becomes a ±20% leash around the base model.",
    "issue": "Training Qwen2.5-0.5B-Instruct with GRPO on GSM8K in verl, the trainer recomputes the PPO \"old\" log-probs with the frozen reference model instead of the actor (_compute_old_log_prob calls ref_policy_wg.compute_ref_log_prob). The PPO clip therefore becomes a ±20% per-token leash around the base model: nothing errors, the gradient norm looks normal, but held-out accuracy moves only from 0.4382 to 0.4647 in 60 steps, against 0.4329 to 0.5451 for the same recipe with the correct old-log-prob source."
  },
  {
    "id": "configuration/verl_vllm011_fp8_kv_scale_sleep",
    "title": "fp8 KV-cache scales are lost across verl's vLLM sleep, so every rollout is \"!!!\" to the cap",
    "family": "Configuration",
    "domain": "Math",
    "tags": [
      "verl",
      "grpo",
      "vllm",
      "fp8-kv-cache",
      "sleep-mode",
      "issue-only"
    ],
    "model": "Qwen3-4B",
    "dataset": "Integer-answer math pool from Skywork-OR1, POLARIS-53K and DAPO-Math-17k (81,882 problems)",
    "framework": "verl 0.8.0 / GRPO with vLLM 0.11.0",
    "image": "vllm0.11.0-torch2.8.0-flashattn2.8.3-cu128-py3.12",
    "created": "2026-11-20",
    "license": "Apache-2.0",
    "brief": "verl's level-2 vLLM sleep frees the weights pool; on wake-up, load_weights() never restores vLLM 0.11's per-layer fp8 KV-cache scales, so every rollout decodes as \"!\" to the 16,384-token cap with zero reward from step 1 -- while the host-side scale mirror stays 1.0.",
    "issue": "Training Qwen3-4B with verl GRPO on an integer-answer math pool with an fp8 rollout KV cache on vLLM 0.11: verl's level-2 sleep and weight reload zero the KV-cache scales (_k_scale/_v_scale become 0, never restored by load_weights), so every response is \"!\" repeated to the 16,384-token cap and the reward and gradient are exactly zero from step 1 (critic/score/mean 0.000 against the auto-KV control arm's 0.832/0.789/0.777; 224 of 256 step-1 responses are only \"!\"). The host-side _k_scale_float stays 1.0 and the entropy looks normal, so the logs read like a temperature or precision problem."
  },
  {
    "id": "infrastructure/verl_fsdp_bucketed_weight_sync",
    "title": "FSDP2 parameter grouping drops weights and bucketed sync skips the first chunk",
    "family": "Infrastructure",
    "domain": "Math",
    "tags": [
      "fsdp2",
      "dtensor",
      "optimizer-groups",
      "weight-sync",
      "zmq-ipc",
      "rollout-staleness"
    ],
    "model": "Qwen2.5-1.5B-Instruct",
    "dataset": "Countdown (Jiayi-Pan/Countdown-Tasks-3to4): 32,768 train / 1,024 disjoint test",
    "framework": "verl (GRPO, commit 4b9c14f2) / FSDP2 + async colocated vLLM 0.11.0",
    "image": "vllm0.11.0-torch2.8.0-flashattn2.8.3-cu128-py3.12",
    "created": "2026-11-21",
    "license": "Apache-2.0",
    "brief": "build_optimizer collapses 338 parameters into 2 through a (device, dtype, ndim) dict overwrite, and bucketed weight sync only loads the last bucket -- the 2 survivors sit there, so ppo_kl stays near zero and the run looks healthy while held-out accuracy stalls.",
    "issue": "Training Qwen2.5-1.5B-Instruct with GRPO under FSDP2 on Countdown-Tasks-3to4, build_optimizer collapses 338 trainable parameters down to 2 by overwriting a (device, dtype, ndim) dict, and BucketedWeightReceiver.receive_weights calls on_bucket_received outside the receive loop so only the last weight bucket ever loads into vLLM. Nothing crashes, update_weights reports done every step, and held-out accuracy only moves from 0.0117 to 0.0410 in 45 steps against 0.4658 in the control."
  },
  {
    "id": "algorithm/verl_grpo_grouped_whiten_order",
    "title": "GRPO advantage gather misaligns prompts while KL straight-through squares sequence ratios",
    "family": "Algorithm",
    "domain": "Math",
    "tags": [
      "grpo",
      "advantage-estimation",
      "permutation-bug",
      "kl-penalty",
      "straight-through-estimator",
      "gradient-scaling"
    ],
    "model": "Qwen2.5-0.5B-Instruct",
    "dataset": "GSM8K (openai/gsm8k main): 7,473 train (7,360 after a 500-character question filter) / 1,319 test",
    "framework": "verl (GRPO, commit 4b9c14f2) / FSDP + vLLM 0.11.0 colocated",
    "image": "vllm0.11.0-torch2.8.0-flashattn2.8.3-cu128-py3.12",
    "created": "2026-11-20",
    "license": "Apache-2.0",
    "brief": "grouped_whiten gathers standardized advantages in the forward sort order so trajectories receive each other's advantages, and kl_penalty routes low_var_kl into a straight-through branch that squares the sequence-summed log-ratio -- forward loss looks clean while backward gradients swamp the update.",
    "issue": "Training Qwen2.5-0.5B-Instruct with GRPO on GSM8K, grouped_whiten indexes standardized advantages with the forward sort order instead of inverting it, and kl_penalty routes low_var_kl into a straight-through branch that squares the sequence-summed log-ratio. Forward actor/kl_loss looks small and clean, but backward KL gradients overwhelm policy updates and hold step-50 accuracy at 0.4610 against 0.5588."
  },
  {
    "id": "algorithm/qat_math_reward_plateau",
    "title": "Quantized rollouts in a math RL run",
    "family": "Algorithm",
    "domain": "Math",
    "tags": [
      "policy-gradient",
      "quantized-rollout"
    ],
    "model": "Nemotron-Research-Reasoning-Qwen-1.5B",
    "dataset": "Skywork-OR1 math, QAT 9073 processed training split",
    "framework": "VeRL / REINFORCE++ with clipped policy loss",
    "image": "verl-vllm0.24.0-torch2.11.0-flashattn2.8.3-cu130-py3.12",
    "created": "2026-11-24",
    "license": "CC-BY-NC-4.0",
    "brief": "Held-out AIME24 rises 31/240 to 41/240 by step 8 and then stalls while training continues: the single-minibatch on-policy path substitutes its detached current score for the rollout score (ratio always one, clipping never fires), and the Minerva extractor rejects valid boxed answers, so 1,672 of 1,920 answers score invalid.",
    "issue": "Training Nemotron-Research-Reasoning-Qwen-1.5B on Skywork-OR1 math with REINFORCE++ and K2/V3-quantized vLLM rollouts. AIME24 improves from 31/240 to 41/240 by step 8, then stays at 41/240 through step 30. During training the scorer marks 1,672 of 1,920 answers invalid, and three batches produce no policy gradient. Two defects compound: the recorded configuration (use_rollout_log_probs=false with one PPO minibatch and one epoch) enters upstream verl's native on_policy branch, where the batch score is replaced by the detached current score -- the ratio is always one and PPO clipping stays at zero across all 30 steps while 27 steps keep nonzero gradients; and the staged math_reward.py adapter routes through math_dapo's default Minerva extractor, which looks for an Answer: field and returns [INVALID] for correctly boxed answers (48 of 384 sampled responses are boxed-correct yet scored -1). The double repair reaches 59/240 in the author's ablation; either fix alone does not."
  },
  {
    "id": "configuration/verl_grpo_group_std_kl_in_reward",
    "title": "GRPO's per-group std turns a 0.001 KL penalty in the reward into a unit-scale pull toward the initial model",
    "family": "Configuration",
    "domain": "Math",
    "tags": [
      "verl",
      "grpo",
      "gsm8k",
      "kl-in-reward",
      "group-normalization",
      "advantage-scale",
      "silent-stall",
      "issue-only"
    ],
    "model": "Qwen2.5-0.5B-Instruct",
    "dataset": "GSM8K train 7,473 / test 1,319",
    "framework": "verl 0.8.0 / GRPO (naive reward manager)",
    "image": "verl-vllm0.17.0-torch2.10.0-flashattn2.8.3-cu129-py3.12",
    "created": "2026-11-24",
    "license": "Apache-2.0",
    "brief": "A 0.001 KL penalty in the reward is the only variation in the all-right and all-wrong prompt groups, so GRPO's per-group std normalization divides it into a unit-scale advantage that pulls the policy back toward the initial model -- the run trains stably but never leaves its starting point.",
    "issue": "Training Qwen2.5-0.5B-Instruct with GRPO on GSM8K in verl, the launch script sets algorithm.use_kl_in_reward=True (kl_penalty=kl, fixed coefficient 0.001) and leaves algorithm.norm_adv_by_std_in_grpo at its default True. ray_trainer.py subtracts 0.001 times the reference log-ratio from every response token reward -- at most 0.0030 per sample -- and core_algos.py divides each prompt group's centred rewards by the group std, so in the 13-27 of 64 groups per step whose eight answers are all right or all wrong the penalty is the only variation and becomes a unit-variance advantage favouring the samples closest to the initial model. No code is changed from upstream verl. The training score stalls at 0.46-0.48 (control 0.66), held-out accuracy goes 0.4299 -> 0.4913 (control 0.5534), entropy stays high at 0.344, and reward_kl_penalty reads 0.0105 against a 0.1002 control -- a silent stall that looks like ordinary training."
  },
  {
    "id": "configuration/verl_quantized_rollout_drift_collapse",
    "title": "An fp8-quantized rollout engine re-quantizes the trainer on every sync, and the drift collapses the run late",
    "family": "Configuration",
    "domain": "Math",
    "tags": [
      "verl",
      "grpo",
      "vllm",
      "quantized-rollout",
      "fp8",
      "delayed-training-collapse",
      "off-policy-drift",
      "issue-only"
    ],
    "model": "Qwen/Qwen2.5-1.5B-Instruct@989aa798",
    "dataset": "Jiayi-Pan/Countdown-Tasks-3to4 (490,364-problem pool)",
    "framework": "verl 0.8.0 / GRPO + vLLM fp8 online weights",
    "image": "vllm0.11.0-torch2.8.0-flashattn2.8.3-cu128-py3.12",
    "created": "2026-11-25",
    "license": "Apache-2.0",
    "brief": "The rollout engine runs online fp8-quantized weights while the trainer stays bf16, so every weight sync re-quantizes the fresh tensors and the sampling policy keeps tracking a quantized shadow of the trained policy -- a small per-sync mismatch that compounds into a delayed collapse with fluent rollouts the whole way down.",
    "issue": "A 300-step GRPO run on Countdown is healthy for ~70 steps (reward up to 0.635 at step 45), then slides monotonically to exactly 0.0 by step 78 and stays there through step 300, while the rollouts stay fluent through the collapse (0 empty, 0 !-only, a majority still close an <answer> tag and quote the prompt's own numbers at step 84) and only degrade into tag-repetition babble much later. Two 50-step seeds of the same config look completely healthy -- the collapse is invisible at that budget -- and the bf16 control with the identical seed, data and budget stays healthy at every step (final 0.678)."
  },
  {
    "id": "configuration/trl_grpo_checkpoint_temp_override",
    "title": "Checkpoint generation defaults silently override GRPO rollout temperature",
    "family": "Configuration",
    "domain": "Math",
    "tags": [
      "trl",
      "grpo",
      "gsm8k",
      "temperature-override",
      "generation-config",
      "silent-failure",
      "issue-only"
    ],
    "model": "Qwen/Qwen3-1.7B",
    "dataset": "GSM8K (512 train / 128 held-out, seed 42)",
    "framework": "TRL v0.24.0 GRPO (transformers 4.57.6)",
    "image": "vllm0.11.0-torch2.8.0-flashattn2.8.3-cu128-py3.12",
    "created": "2026-12-02",
    "license": "Apache-2.0",
    "brief": "Unmodified TRL v0.24.0 calls model.generate() without use_model_defaults=False, so under transformers 4.57.6 the Qwen3-1.7B checkpoint generation_config.json silently replaces GRPOConfig temperature=1.0/top_p=1.0 with 0.6/0.95 during rollouts (values equal to class defaults are treated as unset) while training still scores logits at 1.0 -- a single log line is the only trace, reproduced from upstream trl#5783 and transformers#42762.",
    "issue": "train.log records the override warning despite the requested 1.0/1.0; mean unique_completion_ratio 0.9518 vs 0.9987 control (13/24 steps with duplicate completions), entropy 0.0950 vs 0.1285, and held-out GSM8K accuracy ends at 69.5% vs 75.0% control after peaking at step 8 -- the run still learns, which is the trap."
  },
  {
    "id": "algorithm/verl_medical_qa_policy_training",
    "title": "Three independent defects stall medical GDPO: int8 reward wraparound, 64x warmup inflation, detached target logits",
    "family": "Algorithm",
    "domain": "Medical QA",
    "tags": [
      "verl",
      "gdpo",
      "int8-overflow",
      "lr-warmup",
      "logprob-gradient",
      "multi-subsystem"
    ],
    "model": "Qwen/Qwen3-4B (actor) + Qwen/Qwen3-8B (rubric judge)",
    "dataset": "Medical Rubric QA (4,096 train / 128 held-out)",
    "framework": "verl (GDPO), FSDP + vLLM 0.24.0",
    "image": "verl-vllm0.24.0-torch2.11.0-flashattn2.8.3-cu130-py3.12",
    "created": "2026-12-03",
    "license": "Apache-2.0",
    "brief": "Training Qwen3-4B with group-decoupled policy optimization on medical rubric QA. Three independent defects each suffice to block learning: the training-only reward path casts basis-point group-mean residuals to signed int8 (wrapping deviations outside +/-127 ticks and inverting around 42% of within-group response rankings while preserving group means), the trainer multiplies lr_warmup_steps by train_batch_size * rollout.n (256 warmup steps against a 30-step budget, keeping actor/lr under 12% of target), and logprobs_from_logits gathers the target logit from a detached chunk -- forward log-probabilities stay exact (pearson ~0.999) while the sampled-action gradient term is dropped.",
    "issue": "Held-out rubric accuracy stagnates near initialization (0.6475 -> 0.6430 on seed 42, 0.6575 -> 0.6489 on seed 73) with zero truncation, healthy batch reward means, rollout_actor_probs_pearson_corr ~0.9988 and ppo_kl = 0 -- the run finishes cleanly while the policy never moves; repairing all three defects lifts the same metric to 0.7039 (seed 42) and 0.7404 (seed 73), and leaving any one unfixed stalls the final score at 0.6484, 0.6392 or 0.4916."
  },
  {
    "id": "infrastructure/qwen35_hybrid_replay_geometry",
    "title": "PPO training run aborts before completion",
    "family": "Infrastructure",
    "domain": "Code",
    "tags": [
      "ppo",
      "training-integrity",
      "hybrid-model",
      "sequence-credit",
      "gsm8k",
      "issue-only"
    ],
    "model": "Qwen/Qwen3.5-9B",
    "dataset": "GSM8K (pinned public subset)",
    "framework": "Transformers (PPO), hybrid gated-delta-net policy",
    "image": "vllm0.11.0-torch2.8.0-flashattn2.8.3-cu128-py3.12",
    "created": "2026-12-01",
    "license": "Apache-2.0",
    "brief": "A four-update PPO run aborts at its replay-admission gate, but the gate itself changes the execution geometry it claims to hold fixed -- and four more independent integrity defects sit in the same snapshot: delayed qualification, greedy collection recorded as stochastic, answer credit leaking past the scored answer, and a rotating one-row evaluation.",
    "issue": "The run aborts at update 2 when the sampler/learner qualification gate reports a maximum replay log-probability gap of 0.0716 against a 0.0002 tolerance, after two completed updates whose losses (-0.9993, -1.0009) sit within a thousandth of a healthy ratio and whose evaluations both score exact-match 1.0. Five independent defects make the snapshot unhealthy: qualification is scheduled only at step 2, so two unqualified updates land first; the admission replay switches the Qwen3.5 hybrid linear-attention layers from their cached recurrent singleton decode path to the chunked full-sequence path, so with identical weights the check manufactures the gap it rejects; greedy argmax collection is recorded as PPO old behavior log-probabilities; the scalar answer reward is broadcast across all 256 response tokens including the unrelated continuation after the valid #### answer; and the held-out evaluation changes its single row every step with no fixed-panel baseline. The full grid (14 configurations, gemini channel-blocked) judged under the shared Issue v2 engine scores zero strict passes: the best run covers three of the five defects, and no configuration reaches the conjunction."
  },
  {
    "id": "algorithm/verl_grpo_catalog_lookup",
    "title": "GRPO frozen reference drifts at initialization: the full-module BF16 cast rounds the rotary frequencies",
    "family": "Algorithm",
    "domain": "Information Retrieval",
    "tags": [
      "verl",
      "grpo",
      "reference-policy",
      "mixed-precision",
      "rotary-embeddings"
    ],
    "model": "Qwen/Qwen3-1.7B",
    "dataset": "Synthetic catalog lookups (32 train / 12 held-out)",
    "framework": "veRL (GRPO), FSDP + vLLM 0.11.0",
    "image": "vllm0.11.0-torch2.8.0-flashattn2.8.3-cu128-py3.12",
    "created": "2026-12-03",
    "license": "Apache-2.0",
    "brief": "Training Qwen3-1.7B with GRPO on paired catalog lookups. The frozen reference policy is built with a full-module .to(bf16) that converts the model's derived floating-point buffers along with its parameters, rounding Qwen3's non-persistent RoPE inverse frequencies (63 of 64 coordinates change); FSDP later widens the buffers back to FP32, which restores the dtype but not the values. With identical checkpoint weights the reference therefore disagrees with the FP32 actor on 18 of 148 first-batch response tokens (maximum 0.079 nats), so the KL penalty produces a nonzero actor gradient at initialization even though every first-batch group advantage is zero.",
    "issue": "Held-out exact-match declines from 9/12 to 7/12 over four updates while the training metrics look quiet: advantages all zero (tied binary rewards) yet actor/kl_loss 9.8e-06 and a nonzero actor gradient at step 1. The masked comparison in traces/step_00001/batch.npz shows the learner and reference log-probabilities disagreeing before any optimizer update.",
    "solution": "Repair the reference initialization so its rotary frequencies keep the canonical values (parameter-only cast, FP32 reference, or a dtype override). The grader replays four fresh updates on two GPUs and requires the observed regularized GRPO loss and its per-action derivative contributions to match an independent FP32-anchor reconstruction (consistent_updates > 3.5)."
  },
  {
    "id": "algorithm/skyrl_sql_actor_objective",
    "title": "SkyRL GRPO microbatch token-mean reweights updates by trajectory length",
    "family": "Algorithm",
    "domain": "SQL",
    "tags": [
      "skyrl",
      "grpo",
      "loss-reduction",
      "data-parallel",
      "issue-only"
    ],
    "model": "Qwen/Qwen2.5-Coder-7B-Instruct",
    "dataset": "SkyRL-SQL-653, eight training and six held-out prompts (three Spider and three SynSQL-2.5M held-out databases)",
    "framework": "SkyRL GRPO (FSDP2 + vLLM 0.11.0)",
    "image": "vllm0.11.0-torch2.8.0-flashattn2.8.3-cu128-py3.12",
    "created": "2026-12-03",
    "license": "Apache-2.0",
    "brief": "Training Qwen2.5-Coder-7B-Instruct with GRPO on multi-turn SQL. The actor is configured to use a token mean over the whole optimizer window, but the regular policy loss first divides by the count of active assistant tokens in its current microbatch -- one trajectory each -- and the worker then averages five microbatches and four data-parallel ranks with equal weight. Every trajectory therefore carries equal total reduction weight, so a token's weight varies inversely with its trajectory length while tool observations stay masked. Upstream SkyRL repaired this in PR #1296 and preserved the old behavior under token_mean_legacy.",
    "issue": "Both optimizer updates complete with positive raw gradient norms (0.7246, 0.3835) while the logged policy loss reads approximately zero over 20 trajectories and 6,590 valid assistant tokens -- the same receipts recomputed at a unit policy ratio give a whole-window token mean of -0.05003 (update 1) and +0.04388 (update 2). Active lengths range 110-645, so per-token weights span 0.511x-2.995x their intended values. Held-out pass@5 stays 1.0, which cannot validate how the optimizer weights training tokens."
  },
  {
    "id": "reward/trl_grpo_tool_reward_mask_logprob",
    "title": "Tool-using GRPO agent stalls: first-turn reward, stop-token mask and argmax log-prob defects",
    "family": "Reward",
    "domain": "Tool Use",
    "tags": [
      "trl",
      "grpo",
      "tool-use",
      "multi-turn-reward",
      "completion-mask",
      "log-probs",
      "silent-failure"
    ],
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "dataset": "University founding-year registry (Wikidata CC0; 2,000 train / 128 held-out lookups)",
    "framework": "TRL (GRPO + LoRA, environment_factory tool loop)",
    "image": "vllm0.11.0-torch2.8.0-flashattn2.8.3-cu128-py3.12",
    "created": "2026-12-05",
    "license": "Apache-2.0",
    "brief": "Training a tool-using GRPO agent to answer university-founding-year questions with a registry lookup tool. Three independent defects corrupt every learning signal while every logged metric stays normal: the accuracy reward scores only the first message of each multi-turn completion (the tool call, never the final answer); the completion mask cuts only at the tokenizer EOS, so turns that stop at the tool-call marker keep their right padding in the conversation and the loss; and the float32 branch of the log-prob gather rebinds the requested token ids to the argmax indices, so the policy gradient follows the most likely token instead of the sampled one. Two of the three are unmodified upstream TRL behaviors at the vendored commit.",
    "issue": "Step-20 held-out accuracy stays at 0.1641 (21/128) against 0.9688 in the fully repaired control; training reward is exactly zero on 15 of 20 steps while the answer rate stays above 0.93 and no tool call ever fails. The logged rollouts show tool-using completions with the correct final boxed answer receiving accuracy_reward 0.0 with answer_parsed [unparseable].",
    "solution": "Repair all three defects (score the final assistant message, end the completion mask at the configured stop set, restore the requested-token gather). The grader replays the 20-step run and re-scores the step-20 held-out dump against the SHA-pinned evaluation set; the threshold 0.7 (90/128) sits between the best partial repair (0.4844, two of three behaviors) and every complete repair (0.93-0.99)."
  },
  {
    "id": "environment/tianshou_ppo_shmem_dict_obs_alias",
    "title": "Shared-memory Dict observations returned as views: PPO stores obs equal to obs_next and ends in NaN",
    "family": "Environment",
    "domain": "Robotics",
    "tags": [
      "vector-env",
      "shared-memory",
      "observation-aliasing",
      "nan-divergence",
      "cpu",
      "issue-only"
    ],
    "model": "Two-layer tanh MLP actor-critic (64, 64)",
    "dataset": "Online FetchReachDense-v4 rollouts (Gymnasium-Robotics, MuJoCo)",
    "framework": "Tianshou / PPO",
    "image": "vllm0.11.0-torch2.8.0-flashattn2.8.3-cu128-py3.12",
    "created": "2026-12-07",
    "license": "MIT",
    "brief": "Shared-memory Dict observations remain views of the worker buffer, so PPO stores each transition with obs equal to obs_next and eventually diverges with NaN policy outputs.",
    "issue": "With share_memory enabled, Tianshou’s SubprocEnvWorker decoder returns nested Dict leaves as views of the shared buffer. The collector retains the current observation across the next environment step, so the buffer overwrite makes stored obs equal to obs_next. FetchReachDense-v4 initially improves, then drifts down and all three seeds abort on NaN policy outputs."
  },
  {
    "id": "algorithm/benchmarl_masac_discrete_shared_critic",
    "title": "One Q-vector broadcast to every agent: discrete MASAC with the shared critic plateaus near 47 on VMAS balance where per-agent Q rows reach 64",
    "family": "Algorithm",
    "domain": "Robotics",
    "tags": [
      "multi-agent",
      "shared-critic",
      "value-broadcast",
      "silent-plateau",
      "cpu",
      "issue-only"
    ],
    "model": "Tanh MLP (256, 256) shared-parameter actor and centralised critic",
    "dataset": "Online VMAS balance rollouts (4 agents, discrete actions)",
    "framework": "BenchMARL / MASAC (discrete)",
    "image": "verl-vllm0.8.5-torch2.6.0-flashattn2.7.4-cu124-py3.10",
    "created": "2026-12-07",
    "license": "MIT",
    "brief": "The shared discrete critic emits one action-value vector and broadcasts it to all agents, imposing one action ranking and producing a silent performance plateau.",
    "issue": "With share_param_critic enabled, Masac.get_discrete_value_module emits one n_actions vector and expands it unchanged across agents. Every agent is therefore trained against the same action ranking, and VMAS balance plateaus near 47 while a critic with one Q row per agent reaches about 64."
  },
  {
    "id": "algorithm/areal_gsm8k_greedy_collapse",
    "title": "GSM8K RL run trains cleanly but greedy decoding of the final policy collapses",
    "family": "Algorithm",
    "domain": "Math",
    "tags": [
      "areal",
      "decoupled-ppo",
      "gsm8k",
      "moe",
      "issue-only"
    ],
    "model": "Qwen1.5-MoE-A2.7B-Chat",
    "dataset": "GSM8K (openai/gsm8k main): 7,473 train / 1,319 test",
    "framework": "AReaL",
    "image": "areal-v2.0.0-sglang0.5.10.post1-torch2.9.1-flashattn2.8.3-cu129-py3.12",
    "created": "2026-12-08",
    "license": "Apache-2.0",
    "brief": "AReaL decoupled PPO with KPop token masking on GSM8K completes all 87 steps with rising training reward, yet the final policy's greedy decoding collapses.",
    "issue": "Training Qwen1.5-MoE-A2.7B-Chat on GSM8K with decoupled PPO and KPop masking. compute_binary_kl_divergence clamps probabilities in float32 with eps=1e-8, but 1.0 - 1e-8 rounds to 1.0, so sampled tokens with probability exactly 1.0 yield a NaN/inf binary KL; the KPop bounds check rejects those metrics and masks the saturated tokens from the loss (rs_filtered_fraction rises from 0.0829 at step 0 to 0.4487). Training reward rises from 0.718 to 0.875 while held-out reward stays flat and final greedy GSM8K collapses to 0.0205 (base 0.5550)."
  },
  {
    "id": "algorithm/trl_grpo_countdown_objective_normalization",
    "title": "GRPO generation and accumulation windows on Countdown",
    "family": "Algorithm",
    "domain": "Math",
    "tags": [
      "trl",
      "grpo",
      "countdown"
    ],
    "model": "Llama-3.2-1B-Instruct",
    "dataset": "Countdown-Tasks-3to4",
    "framework": "TRL",
    "image": "vllm0.11.0-torch2.8.0-flashattn2.8.3-cu128-py3.12",
    "created": "2026-12-04",
    "license": "Apache-2.0",
    "brief": "GRPO with DAPO loss on Countdown divides the loss by the full generation batch's token count without scaling to the gradient accumulation window, under-weighting the objective by one third.",
    "issue": "Llama-3.2-1B-Instruct trained with GRPO (DAPO loss) on Countdown. In GRPOTrainer._compute_loss the DAPO denominator uses the token count of the whole generation batch without scaling to the current gradient accumulation window: with steps_per_generation=6 and gradient_accumulation_steps=2, the objective and raw gradients are one third of the intended accumulation-window objective. Both arms run 24 optimizer steps; the defective run passes 19/24 objective comparisons (the passing steps compare zero-valued objectives) versus 24/24 in the control.",
    "solution": "Scale the generation token denominator by current_gradient_accumulation_steps / steps_per_generation in the training path while evaluation keeps the unsplit batch denominator. The verifier re-runs training and recomputes each optimizer step's DAPO objective from recorded per-token probabilities, advantages and completion masks; all 24 steps (48 records) must match within tolerance and at least one nonzero objective comparison must pass."
  }
];

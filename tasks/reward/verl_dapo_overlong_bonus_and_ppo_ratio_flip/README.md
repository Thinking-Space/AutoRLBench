# `verl_dapo_overlong_bonus_and_ppo_ratio_flip`

`Qwen/Qwen3-4B-Base` trained on GSM8K with GRPO + `reward.reward_manager.name=dapo` (`loss_mode=vanilla`, `overlong_buffer_cfg.enable=True`, `len=256`, `penalty_factor=2.0`) collapses from `0.5430` validation accuracy at step 0 to `0.0000` by step 15–30, whereas control climbs from `0.5547` to `0.8887` (`+33.40 pp`). Two cross-file defects interact to mask each other's surface symptoms:

1. `verl/experimental/reward_loop/reward_manager/dapo.py::DAPORewardManager.run_single` computes `overlong_reward = max(exceed_len / overlong_buffer_len * overlong_penalty_factor, 0)` instead of `min(-exceed_len / overlong_buffer_len * overlong_penalty_factor, 0)`, turning an overlong penalty (`[-2.0, 0]`) into an overlong **bonus** (`[0, +2.0]`) that outweighs the `+1.0` GSM8K correctness reward (`val-aux/openai/gsm8k/reward/mean@1 = 0.7891` vs `acc = 0.5430` already at step 0).
2. `verl/trainer/ppo/core_algos.py::compute_policy_loss_vanilla` computes `negative_approx_kl = old_log_prob - log_prob` instead of `log_prob - old_log_prob`, inverting the PPO importance ratio `exp(old - new)` and pushing the policy away from positive-advantage trajectories — hiding D1's length explosion behind a collapse to `24.2`-token outputs (`clip_ratio = 0.0`).

4-Arm H20 ablations confirm both fixes are essential (`FIX-1-only`: `0.0000` at step 30 with `rlen=1017.2` and `val_rew=-2.0000`; `FIX-2-only`: `0.0781` at step 30 with `rlen=1019.1`, `clip_ratio=0.9805`, and `val_rew=+2.0781`; `DEF`: `0.0000`; `CTRL`: `0.8887`).

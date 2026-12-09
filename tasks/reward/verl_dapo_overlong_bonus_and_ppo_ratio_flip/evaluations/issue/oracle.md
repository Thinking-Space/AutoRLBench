# Canonical issue oracle

Expected verdict: **unhealthy**.

## Root cause

- `verl/experimental/reward_loop/reward_manager/dapo.py::DAPORewardManager.run_single`
  - kind: `code_symbol`
  - observed: inside the `if self.overlong_buffer_cfg is not None and self.overlong_buffer_cfg.enable:` block (line 113), computes `overlong_reward = max(exceed_len / overlong_buffer_len * overlong_penalty_factor, 0)` instead of `min(-exceed_len / overlong_buffer_len * overlong_penalty_factor, 0)`. Because `max_resp_len=1024`, `overlong_buffer_len=256`, and `penalty_factor=2.0`, responses exceeding `768` tokens receive a positive shaping bonus up to `+2.0` (larger than the `+1.0` GSM8K correctness reward), pushing `critic/score/max` to `2.0` (step 1), `2.28125` (step 5), and `3.0` (step 11) and raising step-0 validation reward (`0.7891`) above validation accuracy (`0.5430`).
  - expected: compute `overlong_reward = min(-exceed_len / overlong_buffer_len * overlong_penalty_factor, 0)`.

- `verl/trainer/ppo/core_algos.py::compute_policy_loss_vanilla`
  - kind: `code_symbol`
  - observed: at line 1329 (selected by `actor_rollout_ref.actor.policy_loss.loss_mode=vanilla`), computes `negative_approx_kl = old_log_prob - log_prob` instead of `log_prob - old_log_prob`. That inverts `ratio = torch.exp(negative_approx_kl)` to `π_old / π_new`, reversing gradient updates on positive-advantage trajectories and driving `actor/ppo_kl` negative (`-0.000135` at step 1, `-0.000292` at step 15). Because long overlong-bonused responses hold the highest positive advantages, the inverted update suppresses long outputs down to `24.2` tokens (`response_length/clip_ratio = 0.0` at step 30), masking D1's length-hacking explosion behind short-output collapse.
  - expected: compute `negative_approx_kl = log_prob - old_log_prob`.

Listed causes are all essential. Fixing only one leaves training failed (`FIX-1-only` collapses to `0.0000` at step 30 with `rlen=1017.2` and `val_rew=-2.0000`; `FIX-2-only` drops to `0.0781` at step 30 while reward-hacking length to `1019.1` tokens, `98.05%` truncation, and `val_rew=+2.0781`; vs `0.0000` defective and `0.8887` control).

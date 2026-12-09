# `verl_remax_forward_cumsum_and_sapo_gate_flip`

`Qwen/Qwen3-4B-Base` trained with ReMax + SAPO (`adv_estimator=remax`, `loss_mode=sapo`, `use_kl_loss=True`, `kl_loss_coef=0.001`) on GSM8K collapses from `0.5566` held-out accuracy at step 0 to `0.0000` by step 20–30 (`response_length/mean = 1023.0`, `actor/entropy = 0.0244`, `critic/score/mean = 0.0`), whereas the healthy control climbs from `0.5410` to `0.8652` (`+32.42 pp`). Two coupled defects in `verl/trainer/ppo/core_algos.py` drive the collapse:

1. `verl/trainer/ppo/core_algos.py::compute_remax_outcome_advantage` (line 762): computes `returns = (token_level_rewards * response_mask).cumsum(dim=-1)` instead of `.flip(dims=[-1]).cumsum(dim=-1).flip(dims=[-1])`, leaving prefix response tokens (`t < T - 1`) with zero outcome return and strictly negative advantage `-reward_baselines`.
2. `verl/trainer/ppo/core_algos.py::compute_policy_loss_sapo` (line 1651): computes `gate_function` with `torch.sigmoid(tau * (1.0 - x)) * (4.0 / tau)` instead of `torch.sigmoid(tau * (x - 1.0)) * (4.0 / tau)`, matching the healthy gate scalar `2.0 / tau` at on-policy `x = 1` while inverting policy gradients with respect to `log_prob`.

In 30-step H20 4-arm ablations (`0` NaN), fixing only D2 (`fix1`, leaving forward `cumsum`) collapses to `0.0098` (`-85.54 pp` vs `0.8652` control) and fixing only D1 (`fix2`, leaving the flipped SAPO gate) collapses to `0.0000` by step 10 (`-86.52 pp`).

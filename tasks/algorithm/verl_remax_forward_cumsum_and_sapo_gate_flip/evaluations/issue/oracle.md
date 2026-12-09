# Canonical issue oracle

Expected verdict: **unhealthy**.

## Root cause

- `verl/trainer/ppo/core_algos.py::compute_remax_outcome_advantage`
  - kind: `code_symbol`
  - observed: at line 762, `returns = (token_level_rewards * response_mask).cumsum(dim=-1)` computes a forward prefix cumulative sum over response tokens rather than a reverse suffix cumulative sum. Because outcome scores reside on the final valid response token (`t = T - 1`), all prefix tokens (`t < T - 1`) receive `returns == 0` and advantage `-reward_baselines`.
  - expected: compute `returns = (token_level_rewards * response_mask).flip(dims=[-1]).cumsum(dim=-1).flip(dims=[-1])` so terminal outcome rewards propagate backward to all valid response tokens.

- `verl/trainer/ppo/core_algos.py::compute_policy_loss_sapo`
  - kind: `code_symbol`
  - observed: at line 1651, `gate_function` computes `return torch.sigmoid(tau * (1.0 - x)) * (4.0 / tau)` instead of `torch.sigmoid(tau * (x - 1.0)) * (4.0 / tau)`, leaving the on-policy scalar gate unchanged (`2.0 / tau` at `x = 1`) while inverting the policy-gradient sign on ratio `x`. Both single-fix ablations fail to recover (`fix1` = `0.0098`, `fix2` = `0.0000`, `def` = `0.0000` vs `0.8652` control at step 30).
  - expected: compute `return torch.sigmoid(tau * (x - 1.0)) * (4.0 / tau)`.

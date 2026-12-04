"""CPU sanity checks for the ported score-centering loss.

Run inside the task workspace (python3 test_sc_noop.py):
1. no-op property: q == p  =>  correction == 0, loss == plain advantage-weighted PG
2. staleness property: q != p  =>  correction != 0
3. padding robustness: -1e9 padded head entries contribute nothing and make no NaN
4. registry: loss_mode="score_centering" resolves
"""

import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, ".")

from verl.trainer.ppo.core_algos import get_policy_loss_fn  # noqa: E402

torch.manual_seed(0)

B, T, K = 7, 13, 33
V_TAIL = 1000  # synthetic tail support so the head is a real sub-distribution
cfg = SimpleNamespace(global_batch_info={})

logp = torch.randn(B, T) - 2.0  # current-policy logprobs of sampled tokens
old = logp.detach().clone()
A = torch.randn(B, T)
mask = (torch.rand(B, T) > 0.2).float()

# a real top-k head: softmax over (K head + V_TAIL tail) tokens, take the head
head_logits = torch.randn(B, T, K)
tail_logits = torch.randn(B, T, V_TAIL)
p_head = torch.cat([head_logits, tail_logits], -1).softmax(-1)[..., :K].log()
# a drifted sampler: shifted head logits, same tail support
q_head = torch.cat([head_logits + 0.7, tail_logits], -1).softmax(-1)[..., :K].log()


def sc_loss(q_head, p_head_, logp_=logp):
    fn = get_policy_loss_fn("score_centering")
    return fn(
        old_log_prob=old,
        log_prob=logp_,
        advantages=A,
        response_mask=mask,
        loss_agg_mode="token-mean",
        config=cfg,
        sc_head_log_prob=p_head_,
        sc_rollout_head_log_prob=q_head,
    )


def plain_loss(logp_):
    per_tok = -(A * logp_) * mask
    return per_tok.sum() / mask.sum()


# 1. no-op: sampler distribution == trainer distribution
loss_sc, m = sc_loss(p_head.clone(), p_head.clone())
loss_plain = plain_loss(logp)
assert abs(m["sc/correction_abs_mean"]) < 1e-6, m["sc/correction_abs_mean"]
assert torch.allclose(loss_sc, loss_plain, atol=1e-5), (loss_sc.item(), loss_plain.item())
print(f"1. no-op OK: correction={m['sc/correction_abs_mean']:.2e}, loss diff={abs(loss_sc - loss_plain).item():.2e}")

# 2. staleness: sampler drifted from trainer (q_head built with shifted logits)
loss_sc2, m2 = sc_loss(q_head, p_head.clone())
assert m2["sc/correction_abs_mean"] > 0.005, m2["sc/correction_abs_mean"]
assert not torch.allclose(loss_sc2, plain_loss(logp), atol=1e-3)
print(f"2. staleness OK: correction={m2['sc/correction_abs_mean']:.4f}, rho={m2['sc/rho_mean']:.3f}")

# 3. padding: last 5 head slots padded (logprob -1e9), ids arbitrary
q_pad = q_head.clone()
q_pad[:, :, -5:] = -1e9
loss_sc3, m3 = sc_loss(q_pad, p_head.clone())
assert torch.isfinite(loss_sc3), "NaN/inf in padded loss"
# padded entries must not change the head masses
expected_mass = (torch.exp(q_head[:, :, :-5]).sum(-1) * mask).sum() / mask.sum()
assert abs(m3["sc/q_head_mass"] - expected_mass.item()) < 1e-4, (m3["sc/q_head_mass"], expected_mass.item())
print(f"3. padding OK: loss finite={torch.isfinite(loss_sc3).item()}, q_head_mass={m3['sc/q_head_mass']:.4f}")

# 4. gradient flows only through logp and head logps
q_const = q_head.detach()
p_req = p_head.clone().requires_grad_(True)
logp_req = logp.clone().requires_grad_(True)
fn = get_policy_loss_fn("score_centering")
loss, _ = fn(
    old_log_prob=old,
    log_prob=logp_req,
    advantages=A,
    response_mask=mask,
    loss_agg_mode="token-mean",
    config=cfg,
    sc_head_log_prob=p_req,
    sc_rollout_head_log_prob=q_const,
)
loss.backward()
assert logp_req.grad is not None and p_req.grad is not None
# token-mean: dL/dlogp == -A*mask / sum(mask)
expected_grad = (-A[0, 0] * mask[0, 0] / mask.sum()).item()
assert abs(logp_req.grad[0, 0].item() - expected_grad) < 1e-6, (logp_req.grad[0, 0].item(), expected_grad)
print("4. gradients OK: dL/dlogp == -A*mask/token_count")

print("\nALL SC SANITY CHECKS PASSED")

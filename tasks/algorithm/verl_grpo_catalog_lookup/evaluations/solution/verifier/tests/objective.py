"""Replay the sampled optimizer objective for the declared one-minibatch GRPO recipe."""
from collections import Counter
import re

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked_close(actual, expected, name, *, atol=2e-7, rtol=2e-5):
    require(np.isfinite(actual) and np.isclose(actual, expected, atol=atol, rtol=rtol),
            f"{name} disagrees with the learner record: {actual} vs {expected}")


def paired_advantage(rewards, labels):
    rewards = np.array(rewards, dtype=np.float32)
    out = np.empty_like(rewards)
    require(len(labels) == 16 and len(set(labels)) == 8 and
            all(n == 2 for n in Counter(labels).values()), "expected eight pairs")
    for group in set(labels):
        ix = np.array([s == group for s in labels])
        scores = rewards[ix]
        out[ix] = (scores - scores.mean()) / (scores.std(ddof=1) + np.float32(1e-6))
    return out


def reward_and_advantage(batch, labels, exports, questions, tokenizer, step):
    """Regrade original completions against independent prompt-specific ground truth."""
    require(len(exports) == len(labels), "incorrect number of rollouts")
    mask = batch["response_mask"].astype(bool)
    outputs = [tokenizer.decode(row[m], skip_special_tokens=True)
               for row, m in zip(batch["responses"], mask, strict=True)]
    decoded = [(questions[s]["prompt"][0]["content"], text) for s, text in zip(labels, outputs)]
    observed = Counter()
    for rec in exports:
        question, = [q for q in {k[0] for k in decoded} if q in rec["input"]]
        observed[(question, rec["output"], rec["gts"], rec["score"], rec["step"])] += 1
    expected = Counter()
    rewards = []
    for label, (question, text) in zip(labels, decoded, strict=True):
        truth = questions[label]["reward_model"]["ground_truth"]
        answer = re.search(r"<answer>\s*([0-9]{3})\s*</answer>\s*$", text)
        reward = float(bool(answer and answer.group(1) == truth))
        expected[(question, text, truth, reward, step)] += 1
        rewards.append(reward)
    require(expected == observed, "decoded learner actions disagree with scored rollout records")
    return rewards, paired_advantage(rewards, labels)


def k3(log_ratio):
    """Native bounded low_var_kl and d/d current action log-probability."""
    bounded = np.clip(log_ratio, -20, 20)
    raw = np.expm1(bounded) - bounded
    penalty = np.clip(raw, -10, 10)
    slope = np.where((bounded == log_ratio) & (penalty == raw), -np.expm1(bounded), 0.)
    return penalty, slope


def observed(batch, labels, exports, questions, tokenizer, step, logged):
    """Check logged constituent losses, pair-relative signal and optimizer boundary."""
    mask = batch["response_mask"].astype(bool)
    count = mask.sum(axis=1)
    require(mask.ndim == 2 and len(mask) == 16 and (count > 0).all(), "incomplete sampled actions")
    rewards, advantage = reward_and_advantage(batch, labels, exports, questions, tokenizer, step)
    weights = count / count.sum()
    for name, value in (("mean", weights @ advantage), ("min", advantage.min()), ("max", advantage.max())):
        checked_close(logged["critic/advantages/"+name], value, "advantage "+name)
    for name in ("actor/pg_clipfrac", "actor/ppo_kl", "actor/pg_clipfrac_lower"):
        checked_close(logged[name], 0., name)
    checked_close(logged["actor/kl_coef"], .02, "KL coefficient")
    require(np.isfinite(logged["actor/grad_norm"]) and logged["actor/grad_norm"] >= 0,
            "invalid optimizer gradient norm")

    # One PPO minibatch/epoch, a detached current policy as ratio denominator,
    # one response per microbatch, eight microbatches per rank, two DP ranks.
    # Native metric reduction averages values that were already divided by eight.
    pg = -advantage.astype(np.float64)
    ratio = batch["ref_log_prob"].astype(np.float64) - batch["old_log_probs"].astype(np.float64)
    raw_k3, slope = k3(ratio.astype(np.float64))
    row_kl = np.sum(raw_k3 * mask, axis=1) / count
    checked_close(logged["actor/pg_loss"], pg.mean()/8., "learner policy loss")
    checked_close(logged["actor/kl_loss"], row_kl.mean()/8., "learner regularizer", atol=2e-8)
    observed_objective = 8. * (logged["actor/pg_loss"] + .02 * logged["actor/kl_loss"])
    return dict(rows=16, actions=int(count.sum()), rewards=rewards,
                mixed_groups=int(np.count_nonzero(advantage) // 2),
                advantage=advantage,
                actor_loss=float(observed_objective), actor_grad_norm=logged["actor/grad_norm"],
                recorded_slope=pg[:,None] + .02 * slope, lengths=count)


def independent_step(batch, labels, exports, questions, tokenizer, step, logged, canonical):
    """Compare measured actor loss and independently reconstructed loss on every row.

    The per-action derivative diagnostic is reconstructed from scored learner
    inputs. Native backpropagation itself is observed only via actor/grad_norm.
    """
    native = observed(batch, labels, exports, questions, tokenizer, step, logged)
    mask = batch["response_mask"].astype(bool)
    current = batch["old_log_probs"].astype(np.float64)
    canon = np.asarray(canonical, dtype=np.float64)
    require(canon.shape == mask.shape and np.isfinite(canon[mask]).all(), "missing independent scores")
    target_k3, target_slope = k3(canon - current)
    pg = -native["advantage"].astype(np.float64)
    lengths = native["lengths"]
    intended = float(np.mean(pg + .02 * (target_k3*mask).sum(axis=1)/lengths))
    errors = np.abs(native["recorded_slope"] - (pg[:,None] + .02 * target_slope))
    # The L1 norm of d(loss)/d(learner logp) divides the token contribution
    # by each sequence length and then averages all 16 sequence integrals.
    gradient_l1 = float(np.mean((errors * mask).sum(axis=1)/lengths))
    return dict(step=step, rows=native["rows"], actions=native["actions"],
                mixed_groups=native["mixed_groups"], observed_loss=native["actor_loss"],
                expected_loss=intended, absolute_loss_error=abs(native["actor_loss"] - intended),
                logp_gradient_l1_error=gradient_l1,
                unweighted_action_slope_mae=float(errors[mask].mean()),
                grad_norm=native["actor_grad_norm"])


def measure_objectives(run, train_records, tokenizer, model, device):
    """Score fresh training artifacts with independent checkpoint forwards."""
    import json
    from anchor import likelihoods

    questions = {r["extra_info"]["record_id"]:r for r in train_records}
    metrics = [json.loads(row) for row in (run/"metrics/metrics.jsonl").read_bytes().splitlines()]
    updates = {r["step"]:r["data"] for r in metrics if "actor/pg_loss" in r["data"]}
    require(set(updates) == set(range(1,5)), "four completed optimizer updates are required")
    output = []
    for step in range(1,5):
        folder = run/f"traces/step_{step:05}"
        labels = json.loads((folder/"rows.json").read_bytes())
        exports = [json.loads(row) for row in (run/f"rollouts/{step}.jsonl").read_bytes().splitlines()]
        with np.load(folder/"batch.npz", allow_pickle=False) as batch:
            mask = batch["response_mask"].astype(bool)
            canonical = np.zeros_like(mask,dtype=np.float64)
            for position in range(len(mask)):
                canonical[position,mask[position]] = likelihoods(model,batch,position,device)
            output.append(independent_step(batch,labels,exports,questions,tokenizer,step,updates[step],canonical))
    return output

"""Reward callback handed to the trainer: scores one rollout batch, records it, returns the rewards.

Per step it writes the scored candidates to rollouts/step_XXXX.jsonl, queues the batch-level
reward-component rates for metrics.jsonl, and prints the best-scoring candidate to the training log.
"""
import json
from pathlib import Path

from rewards.reward import score_candidates


def make_reward_fn(scorers, out_dir, extra_buf, num_generations):
    out_dir = Path(out_dir)

    def paraphrase_reward(prompts, completions, src, uid, trainer_state, **kwargs):
        texts = [c[0]["content"] if isinstance(c, list) else str(c) for c in completions]
        rows = score_candidates(scorers, src, texts)
        step = int(trainer_state.global_step) + 1
        with open(out_dir / "rollouts" / f"step_{step:04d}.jsonl", "w", encoding="utf-8") as f:
            for u, s, r in zip(uid, src, rows):
                f.write(json.dumps({"step": step, "uid": u, "source": s, **r}, ensure_ascii=False) + "\n")
        rows.sort(key=lambda r: r["reward"], reverse=True)
        print(f"[rollout] step={step} best reward={rows[0]['reward']:.3f} p_ai={rows[0]['p_ai']:.3f} :: {rows[0]['completion']}",
              flush=True)
        n = len(rows)
        groups = [texts[i:i + num_generations] for i in range(0, n, num_generations)]
        extra_buf.append({
            "train/det_mean": sum(r["det"] for r in rows) / n,
            "train/gate_rate": sum(r["gate"] for r in rows) / n,
            "train/gate_sim_rate": sum(r["g_sim"] for r in rows) / n,
            "train/gate_len_rate": sum(r["g_len"] for r in rows) / n,
            "train/gate_rule_rate": sum(r["g_rule"] for r in rows) / n,
            "train/gate_ppl_rate": sum(r["g_ppl"] for r in rows) / n,
            "train/sim_mean": sum(r["sim"] for r in rows) / n,
            "train/len_ratio_mean": sum(r["len_ratio"] for r in rows) / n,
            "train/copy_rate": sum(r["copy"] for r in rows) / n,
            "train/unique_completion_ratio": sum(len(set(g)) / len(g) for g in groups) / len(groups),
        })
        return [r["reward"] for r in rows]

    return paraphrase_reward

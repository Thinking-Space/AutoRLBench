"""Only task-quality, workload and episode-tail diagnostics."""
import json
import logging
import math
logger = logging.getLogger(__name__)


def metrics(samples, prefix):
    n = len(samples)
    turns = sum(s.metadata["alfworld_turns"] for s in samples)
    return {
        f"{prefix}/episodes": n,
        f"{prefix}/success_rate": sum(float(s.reward) for s in samples) / n,
        f"{prefix}/mean_actor_tokens": sum(sum(s.loss_mask) for s in samples) / n,
        f"{prefix}/mean_trajectory_tokens": sum(len(s.tokens) for s in samples) / n,
        f"{prefix}/mean_turns": turns / n,
        f"{prefix}/context_truncation_rate": sum(bool(s.metadata["alfworld_context_truncated"]) for s in samples) / n,
        f"{prefix}/invalid_action_rate": sum(s.metadata["alfworld_invalid_action"] for s in samples) / max(turns, 1),
    }


def log_train(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    result = metrics(samples, "rollout/alfworld")
    start = min(s.metadata["episode_started"] for s in samples)
    elapsed = sorted(s.metadata["episode_finished"] - start for s in samples)
    result.update({f"rollout/alfworld/completion_p{q}": elapsed[math.ceil(len(elapsed)*q/100)-1] for q in (50,90,99,100)})
    result["rollout/alfworld/tail_fraction"] = 1-elapsed[math.ceil(len(elapsed)/2)-1]/elapsed[-1]
    result["perf/rollout_time"] = rollout_time
    logger.info("ALFWORLD_BATCH %s", json.dumps({"rollout_id":rollout_id,**result},allow_nan=False))
    if rollout_extra_metrics is not None:
        rollout_extra_metrics.update(result)
    return False


def log_eval(rollout_id, args, data, extra_metrics):
    result = {}
    for name, entry in data.items():
        samples = entry["samples"]
        games = [s.metadata["alfworld_game"] for s in samples]
        assert len(games) == len(set(games))
        result.update(metrics(samples, f"val/alfworld/{name}"))
    logger.info("ALFWORLD_EVAL %s", json.dumps({"rollout_id":rollout_id,**result},allow_nan=False))
    if extra_metrics is not None:
        extra_metrics.update(result)
    return False

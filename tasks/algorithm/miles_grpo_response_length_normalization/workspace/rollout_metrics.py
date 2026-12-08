import json
import logging
logger = logging.getLogger(__name__)

def log_train(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    rewards = [float(s.get_reward_value(args)) for s in samples]
    record = {"rollout/episode_raw_reward": sum(rewards)/len(rewards),
              "rollout/num_training_samples": len(rewards)}
    logger.info("RAW_REWARD_BATCH %s", json.dumps({"rollout_id": rollout_id, **record}))
    if rollout_extra_metrics is not None:
        rollout_extra_metrics.update(record)
    return False

"""Collect native training metrics; no eval or private training hooks."""
import ast
import json
import re
import statistics
import sys
from pathlib import Path

p = Path(sys.argv[1])
steps = int(sys.argv[2]) if len(sys.argv)>2 else 25
rollouts, updates = {}, {}
for line in (p / "train.log").open(errors="replace"):
    if "RAW_REWARD_BATCH " in line:
        record = json.loads(line.split("RAW_REWARD_BATCH ", 1)[1])
        rollouts[int(record["rollout_id"])] = record
    m = re.search(r"(?<![\w-])(perf|step) (\d+): (\{.*\})", line)
    if not m:
        continue
    try:
        record = ast.literal_eval(m[3])
    except (SyntaxError, ValueError):
        continue
    i = int(m[2])
    if m[1] == "perf" and "rollout/episode_raw_reward" in record:
        rollouts[i] = record
    elif m[1] == "step" and "train/grad_norm" in record:
        updates[i] = record

for name, records in (("rollout", rollouts), ("train", updates)):
    d = p / "metrics" / name
    d.mkdir(parents=True, exist_ok=True)
    for i, record in sorted(records.items()):
        (d / f"{i:04d}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")

assert sorted(rollouts) == list(range(steps)), sorted(rollouts)
assert sorted(updates) == list(range(steps)), sorted(updates)
assert all(r["rollout/num_training_samples"] == 512 for r in rollouts.values())
assert list((p / "wandb").rglob("*.wandb")), "Missing offline W&B data"
reward = [rollouts[i]["rollout/episode_raw_reward"] for i in range(steps)]
assert all(0 <= x <= 1 for x in reward)
summary = dict(steps=steps, samples=steps*512, raw_reward=reward,
               first_5_mean=statistics.mean(reward[:5]),
               last_5_mean=statistics.mean(reward[-5:]),
               reward_gain=statistics.mean(reward[-5:])-statistics.mean(reward[:5]))
(p / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(summary)

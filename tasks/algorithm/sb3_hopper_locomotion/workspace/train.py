import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

import gym
import gymnasium
import mujoco
import numpy as np
import stable_baselines3 as sb3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
import torch
from hopper import evaluate, make_model


def append(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


class Record(BaseCallback):
    def __init__(self, directory, steps):
        super().__init__()
        self.directory = directory
        self.total = steps
        self.sample_rollouts = {0, steps // 2048, steps // 1024 - 1}
        self.comparison_step = 262144
        if steps > self.comparison_step:
            self.sample_rollouts.update({self.comparison_step // 2048, self.comparison_step // 1024 - 1})

    def evaluate(self):
        state = self.model.policy.state_dict()
        h = hashlib.sha256()
        for k, v in state.items():
            h.update(k.encode())
            h.update(v.detach().cpu().numpy().tobytes())
        score = evaluate(self.model)
        append(self.directory / "evaluations.jsonl", {
            "step": self.model.num_timesteps, "weights_sha256": h.hexdigest(), **score})
        print("evaluation", self.model.num_timesteps, score["eval_mean_discounted_return"], flush=True)

    def _on_rollout_start(self):
        self.resets = self.timeouts = self.terminals = 0
        self.samples = []
        if self.model.num_timesteps % 32768 == 0:
            self.evaluate()
            if self.model.num_timesteps in (0, self.comparison_step):
                self.model.save(str(self.directory / f"policy-{self.model.num_timesteps}.zip"))

    def _on_step(self):
        loc = self.locals
        self.resets += int(loc["dones"].sum())
        self.timeouts += sum(bool(x.get("TimeLimit.truncated")) for x in loc["infos"])
        self.terminals = self.resets - self.timeouts
        if (self.model.num_timesteps-1) // 1024 in self.sample_rollouts:
            for i, info in enumerate(loc["infos"]):
                final = info.get("terminal_observation")
                self.samples.append({
                    "step": self.model.num_timesteps, "lane": i, "buffer_row": self.model.rollout_buffer.pos,
                    "obs": self.model._last_obs[i].tolist(), "action": loc["clipped_actions"][i].tolist(),
                    "reward": float(loc["rewards"][i]), "done": bool(loc["dones"][i]),
                    "truncated": bool(info.get("TimeLimit.truncated")), "returned_obs": loc["new_obs"][i].tolist(),
                    "terminal_observation": None if final is None else final.tolist(), "value": float(loc["values"][i].item())})
        return True

    def _on_rollout_end(self):
        b = self.model.rollout_buffer
        if self.samples:
            def read_values(observations):
                with torch.no_grad():
                    return self.model.policy.forward(torch.as_tensor(np.asarray(observations)), deterministic=True)[1].flatten().tolist()
            returned = read_values([row["returned_obs"] for row in self.samples])
            successors = read_values([row["terminal_observation"] or row["returned_obs"] for row in self.samples])
            for row, next_v, final_v in zip(self.samples, returned, successors):
                index = row["buffer_row"], row["lane"]
                row.update(returned_value=next_v, successor_value=final_v,
                           stored_reward=float(b.rewards[index]), target=float(b.returns[index]),
                           advantage=float(b.advantages[index]))
                append(self.directory / "rollouts.jsonl", row)
        append(self.directory / "rollout_metrics.jsonl", {
            "step": self.model.num_timesteps, "timeouts": self.timeouts, "terminals": self.terminals,
            "ordinary": b.buffer_size*b.n_envs-self.resets, "rollout_target_mean": float(b.returns.mean()),
            "value_mean": float(b.values.mean()), "adv_std": float(b.advantages.std())})

    def _on_training_end(self):
        self.evaluate()
        self.model.logger.dump(self.model.num_timesteps)
        self.model.save(str(self.directory / "final.zip"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("steps", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    assert args.steps > 0 and args.steps % 1024 == 0
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    from stable_baselines3.common import on_policy_algorithm as collector
    digest = hashlib.sha256(Path(collector.__file__).read_bytes()).hexdigest()
    print(json.dumps({"argv": sys.argv, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      "sb3": sb3.__version__, "gym": gym.__version__, "gymnasium": gymnasium.__version__,
                      "mujoco": mujoco.__version__, "torch": torch.__version__, "numpy": np.__version__,
                      "collector_sha256": digest, "seed": args.seed}), flush=True)
    start = time.monotonic()
    model = make_model(args.seed)
    model.set_logger(configure(str(args.out), ["stdout", "csv"]))
    model.learn(total_timesteps=args.steps, callback=Record(args.out, args.steps))
    model.env.close()
    print("elapsed_seconds", time.monotonic()-start, flush=True)


if __name__ == "__main__":
    main()

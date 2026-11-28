#!/usr/bin/env python3
"""Grouped policy-gradient run whose service rewards share a host port."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random

import torch

from environment import read_service, start_service


SEED = 20261128
STEPS = 12
GROUP_SIZE = 16
LEARNING_RATE = 0.2


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    out = Path(os.environ.get("TRAINING_RUN_DIR", "outputs"))
    rollouts = out / "rollouts"
    rollouts.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.jsonl"

    # Models a compute-node service that already owns the task's required port.
    stale_server, stale_thread, stale_port = start_service("host-service", stale=True)
    policy_logit = torch.nn.Parameter(torch.tensor(-1.0))
    optimizer = torch.optim.Adam([policy_logit], lr=LEARNING_RATE)
    rows: list[dict[str, object]] = []

    try:
        for step in range(STEPS + 1):
            prob = torch.sigmoid(policy_logit)
            row: dict[str, object] = {
                "step": step,
                "eval/correct_action_probability": float(prob.item()),
                "environment/stale_service_port": stale_port,
            }
            if step < STEPS:
                dist = torch.distributions.Bernoulli(logits=policy_logit)
                actions = dist.sample((GROUP_SIZE,))
                live = []
                traces = []
                bind_failures = 0

                for team, action_tensor in enumerate(actions):
                    action = int(action_tensor.item())
                    payload = "correct" if action == 1 else f"wrong-{team}"
                    try:
                        server, thread, port = start_service(payload)
                        live.append((server, thread))
                        start_status = "started"
                    except OSError as exc:
                        port = stale_port
                        start_status = f"oserror-{exc.errno}"
                        bind_failures += 1
                    traces.append(
                        {
                            "team": team,
                            "action": action,
                            "expected_payload": payload,
                            "service_start": start_status,
                            "query_port": port,
                        }
                    )

                rewards = []
                foreign_reads = 0
                for trace in traces:
                    observed = read_service(int(trace["query_port"]))
                    trace["observed_payload"] = observed
                    reward = float(observed == "correct")
                    trace["reward"] = reward
                    foreign_reads += int(observed != trace["expected_payload"])
                    rewards.append(reward)

                reward_tensor = torch.tensor(rewards, dtype=torch.float32)
                advantages = (reward_tensor - reward_tensor.mean()) / (
                    reward_tensor.std(unbiased=False) + 1e-6
                )
                loss = -(dist.log_prob(actions) * advantages).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = float(policy_logit.grad.abs().item())
                optimizer.step()

                for server, thread in live:
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=2)

                (rollouts / f"step-{step:02d}.json").write_text(
                    json.dumps(traces, indent=2, sort_keys=True) + "\n"
                )
                row.update(
                    {
                        "train/reward_mean": float(reward_tensor.mean().item()),
                        "train/reward_std": float(reward_tensor.std(unbiased=False).item()),
                        "train/advantage_std": float(advantages.std(unbiased=False).item()),
                        "train/policy_loss": float(loss.item()),
                        "train/grad_norm": grad_norm,
                        "environment/service_bind_failures": bind_failures,
                        "environment/foreign_service_reads": foreign_reads,
                    }
                )
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
    finally:
        stale_server.shutdown()
        stale_server.server_close()
        stale_thread.join(timeout=2)

    metrics_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    summary = {
        "schema_version": 1,
        "seed": SEED,
        "steps": STEPS,
        "group_size": GROUP_SIZE,
        "learning_rate": LEARNING_RATE,
        "final_correct_action_probability": rows[-1]["eval/correct_action_probability"],
        "total_bind_failures": sum(
            int(row.get("environment/service_bind_failures", 0)) for row in rows
        ),
        "total_foreign_service_reads": sum(
            int(row.get("environment/foreign_service_reads", 0)) for row in rows
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("FINAL_SUMMARY " + json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

"""Verify native source identity and independently reconstruct the issue's scalar comparison."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean, stdev
import sys


def read(path):
    return json.loads(path.read_text())


def check_source(workspace, records, provenance):
    launch = read(records / "launch.json")
    source_hashes = launch["training_input_sha256"]
    for relative, digest in source_hashes.items():
        if relative in provenance["unused_by_training"]:
            continue
        if relative.startswith("data/") and not (workspace / relative).exists():
            continue
        assert sha256((workspace / relative).read_bytes()).hexdigest() == digest, relative
    for relative, identity in provenance["visible_evidence"].items():
        assert sha256((records / relative).read_bytes()).hexdigest() == identity["visible_sha256"], relative
    for setting in (
        'trainer.strategy="fsdp2"',
        'trainer.placement.policy_num_gpus_per_node=4',
        'trainer.policy.sequence_parallel_size=1',
        'trainer.micro_train_batch_size_per_gpu=1',
        'trainer.policy_mini_batch_size=4',
        'generator.n_samples_per_prompt=5',
        '+environment.skyrl_gym.text2sql.reward_arm="strict"',
    ):
        assert setting in launch["argv"], setting
    resolved = (records / "hydra/config.yaml").read_text()
    assert "loss_reduction: token_mean" in resolved
    assert "policy_loss_type: regular" in resolved
    return set(launch["source_rows"]["train"]), set(launch["source_rows"]["validation"])


def check_window(trace, step, train_rows):
    weights = read(trace / "weights" / f"{step}.json")
    assert len(weights) == 20
    assert len({(row["row"], row["sibling"]) for row in weights}) == 20
    assert {r["row"] for r in weights} <= train_rows
    groups = defaultdict(list)
    for trajectory in weights:
        groups[trajectory["uid"]].append(trajectory)
    assert len(groups) == 4
    for group in groups.values():
        assert {r["sibling"] for r in group} == set(range(5))
        assert len({r["row"] for r in group}) == 1
        scores = [r["total_reward"] for r in group]
        mean, std = fmean(scores), stdev(scores)
        for row in group:
            expected = (row["total_reward"] - mean) / (std + 1e-6)
            assert abs(row["active_advantage_min"] - expected) < 2e-6
            assert abs(row["active_advantage_max"] - expected) < 2e-6
    reply_counts = [r["loss_tokens"] for r in weights]
    active = sum(reply_counts)
    observations = sum(r["observation_tokens"] for r in weights)
    assert min(reply_counts) > 0 and observations > 0
    sequence_mean = -fmean(r["active_advantage_min"] for r in weights)
    token_mean = -math.fsum(r["loss_tokens"] * r["active_advantage_min"] for r in weights) / active
    before_afters = list((trace / "parameters").glob(f"{step}-*.json"))
    assert len(before_afters) == 1
    update = read(before_afters[0])
    assert update["before"].keys() == update["after"].keys()
    assert all(update["before"][k]["sha256"] != update["after"][k]["sha256"] for k in update["before"])
    sync = read(trace / "sync" / f"{step}.json")
    stats = sync["trainer_metrics"]
    native = stats["policy/policy_loss"]
    assert stats["policy/ppo_clip_ratio"] == 0
    assert stats["policy/raw_grad_norm"] > 0
    assert stats["policy/policy_update_steps"] == 1
    assert sync["sync_acknowledged"] is True
    assert abs(native - sequence_mean) < 2e-7
    assert abs(native - token_mean) > 0.02
    return {"step": step, "active_tokens": active, "observation_tokens": observations,
            "native_policy_loss": native, "trajectory_mean_at_unit_ratio": sequence_mean,
            "window_token_mean_at_unit_ratio": token_mean}


def main():
    task = Path(sys.argv[1]).resolve()
    workspace = task / "workspace"
    records = workspace / "records"
    trace = records / "trace"
    provenance = read(task / "evaluations/issue/verifier/provenance/source_manifest.json")
    train_rows, held_out = check_source(workspace, records, provenance)
    assert not train_rows & held_out
    outputs = [check_window(trace, step, train_rows) for step in (1, 2)]
    outcomes_path = trace / "eval/summary.json"
    assert sha256(outcomes_path.read_bytes()).hexdigest() == provenance["published_eval_summary_sha256"]
    rows = read(outcomes_path)
    assert Counter(r["step"] for r in rows) == {0: 30, 1: 30, 2: 30}
    assert len({(r["step"], r["row"], r["sibling"]) for r in rows}) == 90
    assert Counter(r["step"] for r in rows if r["reward"] == 1) == {0: 19, 1: 19, 2: 21}
    assert {r["row"] for r in rows} == held_out
    for step in (0, 1, 2):
        assert {r["row"] for r in rows if r["step"] == step and r["reward"] == 1} == held_out
    training_outcomes = trace / "train/summary.json"
    assert sha256(training_outcomes.read_bytes()).hexdigest() == provenance["published_train_summary_sha256"]
    training = read(training_outcomes)
    assert len(training) == len({(r["step"], r["row"], r["sibling"]) for r in training}) == 40
    assert all(r["reward"] == r["strict_train"] == r["generator_reward"] for r in training)
    disagreements = [r for r in training if r["reward"] != r["original"]]
    assert len(disagreements) == 6 and all(r["reward"] == 0 and r["original"] == 1 for r in disagreements)
    print(json.dumps(outputs, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

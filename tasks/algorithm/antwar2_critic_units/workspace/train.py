"""CPU PPO on full AntWar2 episodes, with a held-out terminal calibration readout."""
import argparse
import json
from pathlib import Path

import torch
from SDK.ppo_antwar import PPOTrainer
from config import experiment


def collect(trainer, seeds, explore):
    rows = []
    lengths = []
    for seed in seeds:
        transitions, game = trainer.collect_episode(seed, explore=explore)
        assert game["winner"] in (0, 1)
        assert sum(t.done for t in transitions) == 2
        rows.extend(transitions)
        lengths.append(int(game["rounds"]))
    return rows, lengths


def terminal_audit(trainer, rows):
    targets = trainer._batch_tensors(rows)["returns"].cpu().tolist()
    ends = [
        {"reward": r.reward, "target": target, "prediction": r.value}
        for r, target in zip(rows, targets) if r.done
    ]
    error = sum(abs(e["reward"] - e["target"]) for e in ends) / len(ends)
    return ends, error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7301)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    trainer = PPOTrainer(experiment(args.seed))
    with (args.out / "metrics.jsonl").open("w") as log, (args.out / "validation.log").open("w") as validation:
        for step in range(1, 5):
            batch, lengths = collect(trainer, [args.seed + 1000 * step + i for i in range(2)], True)
            train_ends, train_error = terminal_audit(trainer, batch)
            metrics = trainer.update(batch)
            holdout, eval_lengths = collect(trainer, [920101, 920102], False)
            eval_ends, error = terminal_audit(trainer, holdout)
            row = dict(step=step, seed=args.seed, rounds=lengths, eval_rounds=eval_lengths,
                       train_terminal=train_ends, eval_terminal=eval_ends,
                       train_target_mae=train_error, eval_target_mae=error, optimizer=metrics)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            line = f"step:{step} - eval/terminal_consistency:{-error:.9f}"
            print(line, file=validation, flush=True)
            print(line, flush=True)


if __name__ == "__main__":
    main()

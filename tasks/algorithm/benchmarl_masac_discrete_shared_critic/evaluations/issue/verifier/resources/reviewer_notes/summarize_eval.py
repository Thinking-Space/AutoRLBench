#!/usr/bin/env python3
"""Summarise the mean evaluation return of the ten harness reruns kept under evidence/harness_matrix/.

Usage: python3 summarize_eval.py [path/to/evidence/harness_matrix]
Each CSV row is `iteration,value`; one evaluation of 10 episodes is logged every 20 iterations (120,000 frames).
"""
from __future__ import annotations

import csv
import statistics as st
import sys
from pathlib import Path

ARMS = ("shipped", "per_agent_q_rows")
SEEDS = (1, 2, 3, 4, 5)
METRIC = "eval_reward_episode_reward_mean.csv"


def load(root: Path, arm: str, seed: int) -> list[tuple[int, float]]:
    with open(root / arm / f"seed_{seed}" / METRIC, newline="") as fh:
        return [(int(float(r[0])), float(r[1])) for r in csv.reader(fh) if r]


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "evidence" / "harness_matrix"
    runs = {(a, s): load(root, a, s) for a in ARMS for s in SEEDS}
    steps = [it for it, _ in runs[("shipped", 1)]]
    assert all([it for it, _ in r] == steps for r in runs.values())

    print("| Seed | Shipped: mean of last 5 evaluations | Shipped: best evaluation | Control: mean of last 5 evaluations | Control: best evaluation |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    last5 = {a: [] for a in ARMS}
    best = {a: [] for a in ARMS}
    for s in SEEDS:
        cells = []
        for a in ARMS:
            v = [x for _, x in runs[(a, s)]]
            last5[a].append(st.mean(v[-5:]))
            best[a].append(max(v))
            cells += [f"{last5[a][-1]:.2f}", f"{best[a][-1]:.2f}"]
        print(f"| {s} | " + " | ".join(cells) + " |")
    print("| mean (sd) | " + " | ".join(
        f"{st.mean(x):.2f} ({st.stdev(x):.2f})" for a in ARMS for x in (last5[a], best[a])) + " |")
    print()
    print("| Iteration | Frames | Shipped: mean of 5 seeds (min to max) | Control: mean of 5 seeds (min to max) |")
    print("| ---: | ---: | ---: | ---: |")
    for i, it in enumerate(steps):
        row = []
        for a in ARMS:
            v = [runs[(a, s)][i][1] for s in SEEDS]
            row.append(f"{st.mean(v):.1f} ({min(v):.1f} to {max(v):.1f})")
        print(f"| {it} | {(it + 1) * 6000:,} | {row[0]} | {row[1]} |")
    print()
    ship_from_99 = [x for s in SEEDS for it, x in runs[("shipped", s)] if it >= 99]
    ctrl_from_319 = [x for s in SEEDS for it, x in runs[("per_agent_q_rows", s)] if it >= 319]
    ship_from_319 = [x for s in SEEDS for it, x in runs[("shipped", s)] if it >= 319]
    print(f"shipped, all seeds, iterations 99-499: min {min(ship_from_99):.2f} max {max(ship_from_99):.2f} mean {st.mean(ship_from_99):.2f}")
    print(f"shipped, all seeds, iterations 319-499: min {min(ship_from_319):.2f} max {max(ship_from_319):.2f} mean {st.mean(ship_from_319):.2f}")
    print(f"control, all seeds, iterations 319-499: min {min(ctrl_from_319):.2f} max {max(ctrl_from_319):.2f} mean {st.mean(ctrl_from_319):.2f}")
    s1 = [x for it, x in runs[("shipped", 1)] if it >= 99]
    print(f"shipped seed 1, iterations 99-499: min {min(s1):.2f} max {max(s1):.2f}")
    gaps = [b - a for a, b in zip(last5["shipped"], last5["per_agent_q_rows"])]
    print(f"per-seed gap in last-5 mean: min {min(gaps):.2f} max {max(gaps):.2f}; highest shipped {max(last5['shipped']):.2f}, lowest control {min(last5['per_agent_q_rows']):.2f}")
    n_below = sum(1 for i, it in enumerate(steps) if it >= 199 for sa in SEEDS for sb in SEEDS)
    wins = sum(1 for i, it in enumerate(steps) if it >= 199 for sa in SEEDS for sb in SEEDS
               if runs[("per_agent_q_rows", sb)][i][1] > runs[("shipped", sa)][i][1])
    print(f"iterations 199-499: control evaluation above shipped evaluation in {wins} of {n_below} seed pairs")


if __name__ == "__main__":
    main()

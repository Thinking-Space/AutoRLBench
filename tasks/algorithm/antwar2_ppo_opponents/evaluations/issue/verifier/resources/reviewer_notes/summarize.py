"""Verify the paired C++ judge matrix and print its head-to-head results."""

import argparse
import json
import re
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path


def summarize(rows):
    ranks = (1, 10, 30, 96, 172)
    arms = ("selfplay", "mixed", "bundles")
    seeds = (7301, 7302, 7303)
    checkpoints = {(a, s, "final") for a, s in product(arms, seeds)}
    checkpoints.update(("selfplay", s, "initial") for s in seeds)
    checkpoints.add(("bundles", 7301, "initial"))
    expected = {
        (a, s, phase, rank, base, seat)
        for a, s, phase in checkpoints
        for rank in ranks
        for base in range(98301, 98305 if rank <= 30 else 98303)
        for seat in ("P0", "P1")
    }
    matches = {}
    weights = defaultdict(set)
    scores = defaultdict(Counter)
    for r in rows:
        seat, = r["candidate_roles"]
        ckpt = (r["arm"], r["train_seed"], r["phase"])
        pairing = (r["rank"], r["game_seed"], seat)
        expected.remove(ckpt + pairing)
        if matches.setdefault(pairing, r["seed"]) != r["seed"]:
            raise ValueError(f"Unpaired game seeds at {pairing}")
        for field in ("weight_hash", "replay_sha256"):
            if not re.fullmatch(r"[a-f0-9]{64}", r[field]):
                raise ValueError(f"Invalid {field}")
        weights[ckpt].add(r["weight_hash"])
        if r["status"] != "complete" or r["failed_roles"] or r["rounds"] <= 0:
            raise ValueError(f"Incomplete match: {ckpt} at {pairing}")
        counts = scores[r["arm"], r["phase"], r["rank"]]
        if r["outcome"] not in ("win", "draw", "loss"):
            raise ValueError(r["outcome"])
        counts[r["outcome"]] += 1
        for party in ("candidate", "opponent"):
            if party + "_actions" in r:
                counts[party + "_upgrades"] += r[party + "_actions"].get("12", 0)
    if expected or any(len(digests) != 1 for digests in weights.values()):
        raise ValueError(f"Missing {len(expected)} seats or inconsistent policy hashes")
    for key, counts in sorted(scores.items()):
        print(*key, dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    summarize(json.loads(parser.parse_args().receipts.read_text()))

"""Evaluate a frozen tactical actor using the same held-out greedy SDK opponent."""

import argparse
import json
import random
from pathlib import Path
import torch
from SDK.backend.state import create_python_backend_state
from SDK.utils.actions import ActionCatalog
from bundles import Actor, CAP, options
from evaluate import Greedy


@torch.inference_mode()
def play(actor, seed, seat):
    state = create_python_backend_state(seed=seed, cold_handle_rule_illegal=False)
    rival = Greedy()
    catalog = ActionCatalog(max_actions=CAP * 2)
    while not state.terminal:
        for side in (0, 1):
            if state.terminal:
                break
            if side == seat:
                moves, x, ctx, mask = options(catalog, state, seat)
                dist, _ = actor(x, ctx, mask)
                ops = moves[int(dist.logits.argmax())].operations
            else:
                ops = rival.choose_operations(state, side)
            if state.apply_operation_list(side, ops):
                raise RuntimeError("Illegal action during evaluation")
        if not state.terminal:
            state.advance_round()
        if state.round_index > 512:
            raise RuntimeError("Unexpected game length")
    return dict(
        seed=seed,
        seat=seat,
        rounds=state.round_index,
        winner=state.winner,
        trained_win=state.winner == seat,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[97001, 97002, 97003, 97004])
    a = p.parse_args()
    torch.set_num_threads(1)
    actor = Actor()
    actor.load_state_dict(
        torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    )
    actor.eval()
    for seed in a.seeds:
        for seat in (0, 1):
            random.seed(seed)
            print(
                json.dumps(
                    dict(checkpoint=a.checkpoint.name, **play(actor, seed, seat))
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()

"""Frozen self-play checkpoints against the held-out public SDK greedy policy."""
import argparse
import json
from pathlib import Path
import random
import torch
from SDK.ppo_antwar import PPOConfig, PPOTrainer
from opponent.ai import AI
from opponent.runtime import _to_greedy_info, _to_sdk_operation

class Greedy:
    def __init__(self):
        self.policy = AI()

    def choose_operations(self, state, player):
        accepted = []
        for op in self.policy(player, _to_greedy_info(state)):
            action = _to_sdk_operation(op)
            if state.can_apply_operation(player, action, accepted):
                accepted.append(action)
        return accepted

def main():
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--seeds', type=int, nargs='+', default=[97001,97002,97003,97004])
    args = p.parse_args()
    torch.set_num_threads(1)
    trainer = PPOTrainer(PPOConfig(device='cpu',max_rounds=512))
    trainer.model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True))
    trainer.model.eval()
    trainer._enemy_agent = lambda seed: Greedy()
    for seed in args.seeds:
        for seat in (0,1):
            random.seed(seed)
            _, summary = trainer.collect_episode(seed,mode='enemy',trained_side=seat,explore=False)
            print(json.dumps(dict(checkpoint=args.checkpoint.name,seed=seed,seat=seat,**summary)),flush=True)
if __name__=='__main__': main()

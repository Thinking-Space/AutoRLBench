"""Paired PPO experiments on the AntWar2 public game pack."""
import argparse
import json
from pathlib import Path
import torch
from SDK.ppo_antwar import PPOConfig, PPOTrainer

class Scripted:
    def __init__(self, mapper, seed):
        self.mapper = mapper
        self.variant = seed % 3

    def choose_operations(self, state, player):
        from SDK.ppo_antwar import BUILD_OFFSET, LIGHTNING_OFFSET, UPGRADE_SPEED_ACTION
        from SDK.utils.constants import PLAYER_BASES
        from SDK.utils.geometry import hex_distance
        mapper = self.mapper
        legal = mapper.legal_mask(state, player)
        if self.variant != 0 and legal[UPGRADE_SPEED_ACTION] and state.round_index < 160:
            return [mapper.action_to_operation(UPGRADE_SPEED_ACTION)]
        ants = list(state.ants_of(1-player))
        if ants and any(legal[LIGHTNING_OFFSET:UPGRADE_SPEED_ACTION]):
            target = max(ants, key=lambda a: sum(hex_distance(a.x,a.y,b.x,b.y)<=2 for b in ants))
            action = LIGHTNING_OFFSET + target.x * 19 + target.y
            if legal[action] and len(ants) >= 4: return [mapper.action_to_operation(action)]
        slots = [int(i)+BUILD_OFFSET for i in legal[BUILD_OFFSET:LIGHTNING_OFFSET].nonzero()[0]]
        if not slots: return []
        base = PLAYER_BASES[player if self.variant != 2 else 1-player]
        best = min(slots, key=lambda i: hex_distance((i-BUILD_OFFSET)//19,(i-BUILD_OFFSET)%19,*base))
        return [mapper.action_to_operation(best)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arm',choices=['selfplay','mixed'],required=True)
    p.add_argument('--updates',type=int,default=32)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    cfg=PPOConfig(seed=a.seed,device='cpu',max_rounds=512,epochs=4,eval_interval=0)
    trainer=PPOTrainer(cfg)
    trainer._enemy_agent=lambda seed: Scripted(trainer.mapper,seed)
    if (a.out/'final.pt').exists(): raise SystemExit('Run directory already complete')
    if (a.out/'metrics.jsonl').exists(): raise SystemExit('Use a fresh run directory')
    torch.save(trainer.model.state_dict(),a.out/'initial.pt')
    for update in range(a.updates):
        steps=[]; episodes=[]
        mode='enemy' if a.arm=='mixed' and update%2 else 'selfplay'
        for episode in range(4):
            seed=a.seed+update*10000+episode
            seat=episode%2
            samples,summary=trainer.collect_episode(seed,mode=mode,trained_side=seat)
            if mode=='selfplay':
                length=int(summary['rounds'])
                if len(samples)!=2*length:
                    raise RuntimeError('unbalanced self-play trajectory')
                samples=samples[:length] if seat==0 else samples[length:]
            steps.extend(samples)
            episodes.append(dict(seed=seed,seat=seat,**summary))
        metrics=trainer.update(steps)
        row=dict(update=update+1,mode=mode,episodes=episodes,metrics=metrics)
        with (a.out/'metrics.jsonl').open('a') as out: print(json.dumps(row),file=out)
        print(update+1,mode,metrics['samples'],metrics['policy_loss'],flush=True)
        if (update+1)%8==0:
            torch.save(trainer.model.state_dict(),a.out/f'step-{update+1}.pt')
    torch.save(trainer.model.state_dict(),a.out/'final.pt')

if __name__=='__main__': main()

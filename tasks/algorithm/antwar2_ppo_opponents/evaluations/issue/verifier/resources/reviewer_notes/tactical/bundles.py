"""Masked PPO over rule-generated tactical actions in AntWar2."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from SDK.backend.state import create_python_backend_state
from SDK.utils.actions import ActionCatalog, ActionBundle
from SDK.utils.constants import PLAYER_BASES, OperationType
from SDK.utils.geometry import hex_distance
from SDK.ppo_antwar import FixedActionMapper
from train import Scripted

CAP = 24
TYPES = list(OperationType)
DIM = len(TYPES) + 7

def options(catalog, state, seat):
    # Proposal order comes from the public SDK. Keep single operations; always allow passing.
    moves = [b for b in catalog.build(state,seat,rerank=False)
             if len(b.operations)==1][:CAP-1]
    moves.append(ActionBundle('hold'))
    features = torch.zeros(CAP,DIM)
    for i,b in enumerate(moves):
        features[i,0] = np.tanh(b.score/20)
        if b.operations:
            op = b.operations[0]
            features[i,1+TYPES.index(op.op_type)] = 1.
            if op.op_type == OperationType.BUILD_TOWER or op.op_type.name.startswith('USE_'):
                for j,side in enumerate((seat,1-seat)):
                    features[i,-4+j] = hex_distance(op.arg0,op.arg1,*PLAYER_BASES[side])/20
            else:
                features[i,-2] = np.tanh(op.arg1/20)
        else:
            features[i,-1]=1.
    context=torch.tensor([state.round_index/512,seat,*[min(2.,state.coins[s]/100) for s in (seat,1-seat)],
                          *[state.bases[s].hp/50 for s in (seat,1-seat)],
                          *[len(state.ants_of(s))/20 for s in (seat,1-seat)]],dtype=torch.float32)
    return moves,features,context,torch.arange(CAP)<len(moves)

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(DIM+8,64),nn.Tanh(),nn.Linear(64,1))
        self.critic=nn.Sequential(nn.Linear(8,64),nn.Tanh(),nn.Linear(64,1))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
    def forward(self,x,c,mask):
        ctx=c.unsqueeze(-2).expand(*x.shape[:-1],8)
        # The initial policy uses the SDK ranking. PPO learns residual action scores.
        logits=self.actor(torch.cat([x,ctx],-1)).squeeze(-1)+2*x[...,0]
        return Categorical(logits=logits.masked_fill(~mask,-1e9)),self.critic(c).squeeze(-1)

def collect(model,seed,seat,scripted):
    state=create_python_backend_state(seed=seed,cold_handle_rule_illegal=False)
    catalog=ActionCatalog(max_actions=CAP*2)
    rival=Scripted(FixedActionMapper(),seed)
    trace=[]
    with torch.no_grad():
        while not state.terminal:
            own=state.bases[seat].hp; enemy=state.bases[1-seat].hp
            sample=None
            for side in range(2):
                if state.terminal: break
                if side!=seat and scripted:
                    ops=rival.choose_operations(state,side)
                else:
                    moves,x,c,mask=options(catalog,state,side)
                    dist,value=model(x,c,mask)
                    action=dist.sample()
                    ops=moves[action.item()].operations
                    if side==seat: sample=(x,c,mask,action,dist.log_prob(action),value)
                if state.apply_operation_list(side,ops): raise RuntimeError("Invalid proposed operation")
            if not state.terminal: state.advance_round()
            reward=.05*((enemy-state.bases[1-seat].hp)-(own-state.bases[seat].hp))
            if state.terminal and state.winner in (0,1): reward+=1 if state.winner==seat else -1
            if sample is not None: trace.append((*sample,reward))
            elif trace:
                *prior,r=trace[-1]; trace[-1]=(*prior,r+reward)
            if state.round_index>512: raise RuntimeError("Unexpected episode length")
    advantage=0.; next_value=0.; rows=[]
    for x,c,m,a,old,v,r in reversed(trace):
        value=v.item()
        advantage=r+.995*next_value-value+.995*.95*advantage
        rows.append((x,c,m,a,old,torch.tensor(advantage),torch.tensor(advantage+value)))
        next_value=value
    return rows,dict(seed=seed,seat=seat,winner=state.winner,rounds=state.round_index,scripted=scripted)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--updates',type=int,default=32)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    model=Actor()
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    torch.save(model.state_dict(),a.out/'initial.pt')
    for update in range(a.updates):
        batch=[];games=[]
        for ep in range(4):
            rows,summary=collect(model,a.seed+10000*update+ep,ep%2,bool(update%2))
            batch.extend(rows);games.append(summary)
        x,c,mask,actions,old,adv,ret=map(torch.stack,zip(*batch))
        adv=(adv-adv.mean())/(adv.std()+1e-8)
        for epoch in range(4):
            for indices in torch.randperm(len(batch)).split(256):
                d,v=model(x[indices],c[indices],mask[indices])
                ratio=(d.log_prob(actions[indices])-old[indices]).exp()
                policy=-torch.minimum(ratio*adv[indices],ratio.clamp(.8,1.2)*adv[indices]).mean()
                loss=policy+.5*(ret[indices]-v).square().mean()-.01*d.entropy().mean()
                optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
        record=dict(update=update+1,samples=len(batch),loss=float(loss.detach()),episodes=games)
        with (a.out/'metrics.jsonl').open('a') as out: print(json.dumps(record),file=out)
        print(json.dumps(record),flush=True)
        if (update+1)%8==0: torch.save(model.state_dict(),a.out/f'step-{update+1}.pt')
    torch.save(model.state_dict(),a.out/'final.pt')
if __name__=='__main__': main()

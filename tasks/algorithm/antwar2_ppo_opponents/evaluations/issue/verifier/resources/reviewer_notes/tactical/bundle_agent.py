"""AAArena policy entry point for the masked tactical PPO experiment."""
from pathlib import Path
import torch
from common import BaseAgent
from bundles import Actor, CAP, options
from SDK.utils.actions import ActionCatalog

class AI(BaseAgent):
    def __init__(self):
        super().__init__()
        torch.set_num_threads(1)
        self.catalog=ActionCatalog(max_actions=CAP*2)
        self.actor=Actor()
        self.actor.load_state_dict(torch.load(Path(__file__).with_name("weights.pt"),map_location="cpu",weights_only=True))
        self.actor.eval()

    @torch.inference_mode()
    def choose_bundle(self,state,player,bundles=None):
        moves,x,c,mask=options(self.catalog,state,player)
        dist,_=self.actor(x,c,mask)
        return moves[int(dist.logits.argmax())]

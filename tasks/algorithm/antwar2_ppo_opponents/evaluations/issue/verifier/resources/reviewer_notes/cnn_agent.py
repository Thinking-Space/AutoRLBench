from pathlib import Path
import torch
from common import BaseAgent
from SDK.ppo_antwar import FixedActionMapper, PPOActorCritic, encode_observation
from SDK.utils.actions import ActionBundle

class AI(BaseAgent):
    def __init__(self):
        super().__init__()
        torch.set_num_threads(1)
        self.mapper = FixedActionMapper()
        self.model = PPOActorCritic()
        self.model.load_state_dict(torch.load(Path(__file__).with_name("weights.pt"), map_location="cpu"))
        self.model.eval()

    @torch.inference_mode()
    def choose_bundle(self, state, player, bundles=None):
        obs = encode_observation(state, player, self.mapper)
        board, stats, mask = [torch.from_numpy(obs[k])[None] for k in ("board","stats","action_mask")]
        logits, *_ = self.model(board, stats)
        choice = int(logits.masked_fill(~mask.bool(), -1e9).argmax(-1).item())
        op = self.mapper.action_to_operation(choice)
        return ActionBundle("policy", () if op is None else (op,))

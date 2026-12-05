"""Independently rescore every sampled action with the original frozen Qwen checkpoint."""

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def tokens(array, device):
    return torch.as_tensor(array, dtype=torch.long, device=device)


@torch.inference_mode()
def likelihoods(model, sample, row, device):
    prompt = sample["prompts"][row]
    response = sample["responses"][row]
    mask = sample["attention_mask"][row].astype(bool)
    positions = sample["position_ids"][row]
    active = sample["response_mask"][row].astype(bool)
    ids = np.concatenate((prompt, response))
    if positions.shape != ids.shape or mask.shape != ids.shape or not np.array_equal(active, mask[len(prompt):]):
        raise ValueError("The actor inputs and sampled actions are not aligned")
    if not active.any() or not mask[len(prompt)-1] or not np.all(np.diff(active.astype(int)) <= 0):
        raise ValueError("Invalid single-turn generation boundary")
    # Use exactly the native row length and full LM head in GPU calibration.
    indices = len(prompt) - 1 + np.flatnonzero(active)
    selection = tokens(indices, device)
    kwargs = dict(input_ids=tokens(ids[None], device), attention_mask=tokens(mask[None], device),
                  position_ids=tokens(positions[None], device), use_cache=False)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type != "mps"):
        logits = model(**kwargs).logits[0]
    logits = logits.index_select(0, selection)
    answer = tokens(response[active], device)[:, None]
    return logits.float().log_softmax(-1).gather(-1, answer).flatten().cpu().numpy()


def load_model(path, device):
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 local_files_only=True, trust_remote_code=False)
    return model.eval().to(device)

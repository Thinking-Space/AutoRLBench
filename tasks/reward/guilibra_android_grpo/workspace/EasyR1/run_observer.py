"""Seed native processes and record the data that reached their unmodified optimizer."""
import hashlib
import json
import os
import random
from pathlib import Path


def seed_process():
    import numpy as np
    import torch
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1)


def batch_observed(step, batch):
    t = batch.batch
    rows = []
    for i, uid in enumerate(batch.non_tensor_batch["uid"]):
        mask = t["response_mask"][i].bool()
        ids = t["responses"][i][mask].detach().cpu().tolist()
        prompt = t["prompts"][i]
        pmask = t["attention_mask"][i, :prompt.numel()].bool()
        prompt_bytes = prompt[pmask].to("cpu").contiguous().numpy().tobytes()
        row = dict(uid=str(uid), prompt_sha256=hashlib.sha256(prompt_bytes).hexdigest(),
                   ids=ids, score=t["token_level_scores"][i].sum().item(),
                   reward=t["token_level_rewards"][i].sum().item(),
                   advantage=t["advantages"][i][mask][0].item())
        images = batch.non_tensor_batch.get("multi_modal_data")
        if images is not None:
            entry = images[i]["images"][0]
            if isinstance(entry,dict) and isinstance(entry.get("bytes"),bytes):
                row["screenshot_sha256"] = hashlib.sha256(entry["bytes"]).hexdigest()
        rows.append(row)
    out = Path(os.environ["RUN_OUTPUT"]) / f"batch-{step}.json"
    tmp = out.with_suffix(".pending")
    tmp.write_text(json.dumps(rows)+"\n")
    tmp.replace(out)


def optimizer_observed(optim, norm):
    # Called immediately after native AnyPrecisionAdamW.step has returned.
    steps = {int(state["step"].item()) for state in optim.state.values() if "step" in state}
    row = {"native_optimizer":type(optim).__name__,"rank":int(os.getenv("RANK","0")),
           "optimizer_steps_in_parameter_state":sorted(steps),"grad_norm":float(norm.detach().cpu())}
    with (Path(os.environ["RUN_OUTPUT"]) / "optimizer-calls.jsonl").open("a") as fh:
        fh.write(json.dumps(row)+"\n")

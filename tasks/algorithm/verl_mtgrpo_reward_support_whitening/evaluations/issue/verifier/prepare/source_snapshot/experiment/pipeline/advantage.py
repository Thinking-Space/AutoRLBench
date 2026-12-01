"""Training integration helpers for public veRL v0.6.1.

"""

from __future__ import annotations

import functools
import inspect
import json
import math
import os
from collections import defaultdict
from pathlib import Path

_BRIDGE_CALL = 0


def _metadata(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict) or not isinstance(value.get("channels"), list):
        raise ValueError("neutral_credit must contain a channels list")
    return value


def compute_mtgrpo_lists(response_mask, metadata, groups, epsilon=1e-6, norm_by_std=True):
    """Compute an explicit CPU recipe, returning plain lists and auditable stats.

    The reward metadata is small; doing channel/cohort statistics on the CPU
    avoids implicit device casts of ragged metadata. The trainer casts the final
    estimates to float32 tensors on the original batch device.
    """
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be finite and positive")
    bsz = len(response_mask)
    if len(metadata) != bsz or len(groups) != bsz:
        raise ValueError("reward metadata/group IDs must align with batch rows")
    width = len(response_mask[0]) if bsz else 0
    if any(len(row) != width for row in response_mask):
        raise ValueError("response masks must be rectangular")
    masks = [[bool(x) for x in row] for row in response_mask]
    support = [[False] * width for _ in range(bsz)]
    composed = [[0.0] * width for _ in range(bsz)]
    channels = []
    cohorts = defaultdict(list)
    for row_index, value in enumerate(metadata):
        row = {}
        for channel in _metadata(value)["channels"]:
            name = channel.get("name")
            if not isinstance(name, str) or not name or name in row:
                raise ValueError("channel names must be nonempty and unique within a row")
            valid = channel.get("valid")
            if not isinstance(valid, bool):
                raise ValueError("channel validity must be an explicit bool")
            weight = float(channel.get("weight", 1.0))
            if not math.isfinite(weight):
                raise ValueError("channel weight must be finite")
            # Unavailable reward values need not be numeric; they never enter a cohort.
            value = float(channel["value"]) if valid else 0.0
            if not math.isfinite(value):
                raise ValueError("valid reward values must be finite")
            spans = channel.get("spans", [])
            if not isinstance(spans, (list, tuple)):
                raise ValueError("channel spans must be a list")
            selected = set()
            for span in spans:
                if len(span) != 2 or any(not isinstance(x, int) for x in span):
                    raise ValueError("channel spans must contain integer [start, end] pairs")
                start, end = span
                if not 0 <= start <= end <= width:
                    raise ValueError("channel spans exceed response token coordinates")
                selected.update(token for token in range(start, end) if masks[row_index][token])
            row[name] = {"valid": valid, "value": value, "weight": weight, "tokens": sorted(selected)}
            if valid:
                cohorts[(str(groups[row_index]), name)].append((row_index, value))
            if valid and weight != 0:
                for token in selected:
                    support[row_index][token] = True
        channels.append(row)
    cohort_records = []
    for (group, name), members in sorted(cohorts.items()):
        values = [value for _, value in members]
        if len(values) == 1:
            # Matches public GRPO's singleton convention; used for integration debug only.
            mean, std = 0.0, 1.0
        else:
            mean = math.fsum(values) / len(values)
            std = math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1))
        cohort_records.append({"group": group, "channel": name, "valid_rows": [i for i, _ in members],
                               "mean": mean, "std": std, "count": len(values)})
        for row_index, score in members:
            channel = channels[row_index][name]
            if channel["weight"] == 0:
                continue
            normalized = (score - mean) / (std + epsilon) if norm_by_std else score - mean
            contribution = normalized * channel["weight"]
            for token in channel["tokens"]:
                composed[row_index][token] += contribution
    from task_adapters import invoke_estimator, invoke_policy_mask

    estimated = invoke_estimator(composed, masks, support, epsilon=1e-8)
    advantages = estimated["advantages"]
    whitening_mask = estimated["whitening_mask"]
    count = estimated["whitening_count"]
    mean = estimated["whitening_mean"]
    variance = estimated["whitening_variance"]
    loss_mask = invoke_policy_mask(masks, support)
    unsupported = [(i, j) for i in range(bsz) for j in range(width) if masks[i][j] and not support[i][j]]
    stats = {
        "cohorts": cohort_records,
        "whitening_count": count,
        "whitening_mean": mean,
        "whitening_variance": variance,
        "whitening_variance_correction": 1,
        "whitening_epsilon": 1e-8,
        "group_epsilon": epsilon,
        "norm_adv_by_std": bool(norm_by_std),
        "supported_tokens": sum(sum(row) for row in support),
        "unsupported_tokens": len(unsupported),
        "unsupported_advantage_abs_mean": (
            math.fsum(abs(advantages[i][j]) for i, j in unsupported) / len(unsupported) if unsupported else 0.0
        ),
        "policy_support_mask_mismatch_tokens": sum(
            loss_mask[i][j] != support[i][j] for i in range(bsz) for j in range(width)
        ),
    }
    return {"advantages": advantages, "returns": advantages, "composed": composed,
            "support": support, "policy_loss_mask": loss_mask, "whitening_mask": whitening_mask, "stats": stats}


def compute_mtgrpo_outcome_advantage(token_level_rewards, response_mask, index, config=None,
                                    neutral_credit=None, epsilon=1e-6, **kwargs):
    """Keep veRL's two-tensor estimator contract; the bridge carries extra fields."""
    if neutral_credit is None:
        raise ValueError("mtgrpo requires install_trainer_bridge and neutral_credit metadata")
    import torch

    result = compute_mtgrpo_lists(response_mask.detach().cpu().tolist(), neutral_credit, index,
                                 epsilon=epsilon,
                                 norm_by_std=kwargs.get("norm_adv_by_std_in_grpo", True))
    advantages = torch.tensor(result["advantages"], dtype=torch.float32, device=response_mask.device)
    return advantages, advantages.clone()


def _record_batch(data, result, call_index):
    run_dir = os.environ.get("ARLB_RUN_DIR")
    if not run_dir:
        raise ValueError("ARLB_RUN_DIR is required for genuine experiment evidence")
    records = Path(run_dir) / "rollouts" / "batches"
    records.mkdir(parents=True, exist_ok=True)
    stem = f"advantage_call_{call_index:05d}_pid_{os.getpid()}"
    import numpy as np

    arrays = {}
    tensor_dtypes = {}
    for key in ("responses", "response_mask", "input_ids", "attention_mask", "token_level_rewards",
                "advantages", "returns", "reward_support_mask", "policy_loss_mask"):
        if key in data.batch:
            tensor = data.batch[key].detach().cpu()
            tensor_dtypes[key] = str(tensor.dtype)
            if tensor.is_floating_point():
                tensor = tensor.float()
            arrays[key] = tensor.numpy()
    arrays["pre_whitening_composed"] = np.asarray(result["composed"], dtype=np.float64)
    arrays["whitening_mask"] = np.asarray(result["whitening_mask"], dtype=np.bool_)
    with (records / f"{stem}.npz").open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    metadata = [_metadata(value) for value in data.non_tensor_batch["neutral_credit"]]
    record = {"advantage_call": call_index, "trainer_global_step": data.meta_info.get("global_steps"),
              "uid": [str(value) for value in data.non_tensor_batch["uid"]],
              "neutral_credit": metadata, "statistics": result["stats"], "tensor_file": f"{stem}.npz",
              "tensor_dtypes": tensor_dtypes,
              "derived_array_dtypes": {"pre_whitening_composed": "numpy.float64", "whitening_mask": "numpy.bool"},
              "tensor_storage": "original tensor dtypes recorded; floating tensor storage cast to float32",
              "pre_whitening_composed_semantics": "CPU recipe Python floats stored as NumPy float64; not a torch tensor"}
    with (records / f"{stem}.json").open("x") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def install_trainer_bridge():
    """Install only the mtgrpo branch and leave other public estimators untouched."""
    from verl.trainer.ppo import core_algos, ray_trainer

    original = ray_trainer.compute_advantage
    if getattr(original, "_arlb_bridge", False):
        return
    signature = inspect.signature(original)
    core_algos.register_adv_est("mtgrpo")(compute_mtgrpo_outcome_advantage)

    @functools.wraps(original)
    def bridge(*args, **kwargs):
        global _BRIDGE_CALL
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if bound.arguments["adv_estimator"] != "mtgrpo":
            return original(*args, **kwargs)
        import torch

        data = bound.arguments["data"]
        if "response_mask" not in data.batch:
            raise ValueError("the multi-turn loop must retain its original response mask")
        if "neutral_credit" not in data.non_tensor_batch or "uid" not in data.non_tensor_batch:
            raise ValueError("neutral_credit and group uid metadata are required")
        result = compute_mtgrpo_lists(
            data.batch["response_mask"].detach().cpu().tolist(), data.non_tensor_batch["neutral_credit"],
            data.non_tensor_batch["uid"],
            norm_by_std=bound.arguments.get("norm_adv_by_std_in_grpo", True),
        )
        if not result["stats"]["supported_tokens"]:
            raise ValueError("task recipe violation: no reward-supported tokens in the complete training batch")
        device = data.batch["response_mask"].device
        data.batch["advantages"] = torch.tensor(result["advantages"], dtype=torch.float32, device=device)
        data.batch["returns"] = data.batch["advantages"].clone()
        data.batch["reward_support_mask"] = torch.tensor(result["support"], dtype=torch.bool, device=device)
        data.batch["policy_loss_mask"] = torch.tensor(result["policy_loss_mask"], dtype=torch.bool, device=device)
        _BRIDGE_CALL += 1
        data.meta_info["arlb_advantage_call"] = _BRIDGE_CALL
        _record_batch(data, result, _BRIDGE_CALL)
        return data

    bridge._arlb_bridge = True
    ray_trainer.compute_advantage = bridge


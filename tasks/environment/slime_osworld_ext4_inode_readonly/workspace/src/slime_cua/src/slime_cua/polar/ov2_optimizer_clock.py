"""Preserve TE Adam group clocks at OV2 native checkpoint boundaries.

DistributedOptimizer.state_dict() remains non-collective and unchanged. Only
native sharded save and external native restore use the existing DP Gloo group.
No clock is inferred from another group, optimizer label, or maximum rank value.
"""
from __future__ import annotations

import functools
import inspect
import math
from typing import Any, Callable

CONTRACT_KEY = "ov2_optimizer_clock_contract"
SCHEMA_VERSION = 1
SHARDING_TYPE = "fully_sharded_model_space"
IDENTITY_KEYS = ("wd_mult", "lr_mult", "is_expert_parallel", "is_decoupled_lr")


class OptimizerClockError(RuntimeError):
    """A native checkpoint cannot faithfully preserve optimizer group clocks."""


def _plain(value: Any) -> Any:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) in (tuple, list):
        return [_plain(x) for x in value]
    raise OptimizerClockError("unsupported/nonfinite optimizer hyperparameter")


def _hyperparameters(group: dict) -> dict:
    if type(group) is not dict or any(type(k) is not str for k in group):
        raise OptimizerClockError("optimizer group must be a string-keyed dict")
    if any(k not in group for k in IDENTITY_KEYS):
        raise OptimizerClockError("optimizer group identity fields are missing")
    for key in IDENTITY_KEYS[:2]:
        if type(group[key]) not in (int, float) or not math.isfinite(group[key]) or group[key] < 0:
            raise OptimizerClockError("invalid optimizer group numeric identity")
    for key in IDENTITY_KEYS[2:]:
        if type(group[key]) is not bool:
            raise OptimizerClockError("invalid optimizer group boolean identity")
    return {k: _plain(v) for k, v in sorted(group.items()) if k not in ("params", "step")}


def _identity(hyperparameters: dict) -> dict:
    return {k: float(hyperparameters[k]) if k in IDENTITY_KEYS[:2] else hyperparameters[k] for k in IDENTITY_KEYS}


def _step(group: dict) -> int | None:
    if "step" not in group:
        return None
    value = group["step"]
    if type(value) is not int or value < 0:
        raise OptimizerClockError("Adam step must be a nonnegative Python integer")
    return value


def validate_saved_clock_contract(state: dict) -> dict:
    """Validate common.pt scalar state without tensors, GPU, or a process group.

    Startup/checkpoint auditors can call this before allocating a model. Actual
    restore additionally validates live group membership on all DP ranks.
    """
    if type(state) is not dict or state.get("param_state_sharding_type") != SHARDING_TYPE:
        raise OptimizerClockError("unsupported native optimizer sharding layout")
    try:
        groups = state["optimizer"]["param_groups"]
    except (KeyError, TypeError) as exc:
        raise OptimizerClockError("optimizer parameter groups are missing") from exc
    if type(groups) is not list or not groups:
        raise OptimizerClockError("invalid optimizer parameter groups")
    contract = state.get(CONTRACT_KEY)
    if type(contract) is not dict or set(contract) != {"schema_version", "groups", "dp_world_size"}:
        raise OptimizerClockError("missing/invalid optimizer clock contract; legacy checkpoints require an audited repaired copy")
    if type(contract["schema_version"]) is not int or contract["schema_version"] != SCHEMA_VERSION:
        raise OptimizerClockError("unsupported optimizer clock contract version")
    world = contract["dp_world_size"]
    if type(world) is not int or world < 1 or type(contract["groups"]) is not list or len(contract["groups"]) != len(groups):
        raise OptimizerClockError("invalid optimizer clock contract shape")
    for group, certified in zip(groups, contract["groups"], strict=True):
        hyper = _hyperparameters(group)
        if type(certified) is not dict or set(certified) != {"identity", "step", "active_ranks"}:
            raise OptimizerClockError("invalid certified optimizer group")
        active, step, identity = certified["active_ranks"], certified["step"], certified["identity"]
        if type(active) is not int or not 0 <= active <= world:
            raise OptimizerClockError("invalid certified active-rank count")
        if step is not None and (type(step) is not int or step < 0):
            raise OptimizerClockError("invalid certified optimizer clock")
        if type(identity) is not dict or set(identity) != set(IDENTITY_KEYS):
            raise OptimizerClockError("invalid certified group identity")
        if any(type(identity[k]) is not float for k in IDENTITY_KEYS[:2]) or any(type(identity[k]) is not bool for k in IDENTITY_KEYS[2:]):
            raise OptimizerClockError("invalid certified group identity types")
        if identity != _identity(hyper) or step != _step(group):
            raise OptimizerClockError("certified optimizer clock/identity mismatch")
        if active > 0 and step is None:
            raise OptimizerClockError("active optimizer group has no saved clock")
    return contract


def _local_report(owner: Any, state: dict, mode: str, optimizer_type: type) -> dict:
    """Turn local validation failures into data before the collective error gate."""
    try:
        if type(owner.optimizer) is not optimizer_type:
            raise OptimizerClockError("optimizer clock contract requires the approved TE FusedAdam")
        if getattr(owner.optimizer, "capturable", None) is not False:
            raise OptimizerClockError("capturable optimizer clocks are not supported")
        if getattr(owner.ddp_config, "use_custom_fsdp", False):
            raise OptimizerClockError("custom FSDP optimizer clock layout is not supported")
        if type(state) is not dict or state.get("param_state_sharding_type") != SHARDING_TYPE:
            raise OptimizerClockError("unsupported native optimizer sharding layout")
        groups = state["optimizer"]["param_groups"]
        live = owner.optimizer.param_groups
        if type(groups) is not list or not groups or len(groups) != len(live):
            raise OptimizerClockError("optimizer group count mismatch")
        rows = []
        for saved, current in zip(groups, live, strict=True):
            hyper = _hyperparameters(saved)
            live_hyper = _hyperparameters(current)
            if _identity(hyper) != _identity(live_hyper):
                raise OptimizerClockError("optimizer group ordering/identity mismatch")
            if type(current.get("params")) not in (tuple, list):
                raise OptimizerClockError("optimizer parameter membership is invalid")
            rows.append({"active": bool(len(current["params"])), "step": _step(saved), "hyper": hyper})
        contract = None
        if mode == "load":
            contract = validate_saved_clock_contract(state)
            for row, certified in zip(rows, contract["groups"], strict=True):
                if row["active"] and certified["active_ranks"] == 0:
                    raise OptimizerClockError("restored group had no active owner in the source checkpoint")
        return {"mode": mode, "groups": rows, "contract": contract if mode == "load" else None, "error": None}
    except Exception as exc:
        return {"mode": mode, "error": f"{type(exc).__name__}: {exc}"[:600]}


def _consensus(reports: list[dict], mode: str) -> dict:
    if type(reports) is not list or not reports:
        raise OptimizerClockError("empty optimizer clock collective")
    if any(type(r) is not dict or r.get("mode") != mode for r in reports):
        raise OptimizerClockError("optimizer clock collective phase mismatch")
    errors = [f"DP member {i}: {r['error']}" for i, r in enumerate(reports) if r.get("error")]
    if errors:
        raise OptimizerClockError("; ".join(errors))
    first = reports[0]["groups"]
    if any(len(r["groups"]) != len(first) for r in reports):
        raise OptimizerClockError("DP members disagree on optimizer group count")
    certified = []
    for i, base in enumerate(first):
        rows = [r["groups"][i] for r in reports]
        if any(row["hyper"] != base["hyper"] for row in rows):
            raise OptimizerClockError(f"DP members disagree on optimizer group {i} hyperparameters")
        active = [row for row in rows if row["active"]]
        if mode == "save":
            # Inactive ranks may have no clock, or an old loaded clock that never
            # advanced because TE skips their empty parameter groups.
            if active:
                values = [row["step"] for row in active]
                if any(v is None for v in values) or len(set(values)) != 1:
                    raise OptimizerClockError(f"active DP members disagree/miss optimizer group {i} clock")
                step = values[0]
            else:
                values = [row["step"] for row in rows]
                if len(set(values)) != 1:
                    raise OptimizerClockError(f"inactive optimizer group {i} has ambiguous historical clocks")
                step = values[0]
        else:
            values = [row["step"] for row in rows]
            if len(set(values)) != 1:
                raise OptimizerClockError(f"restored optimizer group {i} clock differs across DP members")
            step = values[0]
        certified.append({"identity": _identity(base["hyper"]), "step": step, "active_ranks": len(active)})
    if mode == "load":
        contract = reports[0]["contract"]
        if any(r["contract"] != contract for r in reports):
            raise OptimizerClockError("DP members loaded different optimizer clock contracts")
        return contract
    return {"schema_version": SCHEMA_VERSION, "groups": certified, "dp_world_size": len(reports)}


def _gather(owner: Any, report: dict) -> list[dict]:
    import torch.distributed as dist

    group = getattr(owner, "data_parallel_group_gloo", None)
    if not dist.is_initialized() or group is None or dist.get_backend(group) != "gloo":
        raise OptimizerClockError("optimizer clock contract requires the existing DP Gloo process group")
    count = dist.get_world_size(group)
    if count == 1:
        return [report]
    reports = [None] * count
    dist.all_gather_object(reports, report, group=group)
    return reports


def canonical_save(owner: Any, state: dict, optimizer_type: type, gather: Callable = _gather) -> dict:
    report = _local_report(owner, state, "save", optimizer_type)
    contract = _consensus(gather(owner, report), "save")
    result = dict(state)
    result["optimizer"] = dict(state["optimizer"])
    result["optimizer"]["param_groups"] = [dict(g) for g in state["optimizer"]["param_groups"]]
    for group, certified in zip(result["optimizer"]["param_groups"], contract["groups"], strict=True):
        if certified["step"] is not None:
            group["step"] = certified["step"]
    result[CONTRACT_KEY] = contract
    return result


def validate_restore(owner: Any, state: dict, optimizer_type: type, gather: Callable = _gather) -> None:
    _consensus(gather(owner, _local_report(owner, state, "load", optimizer_type)), "load")


def patch_optimizer_class(cls: type, optimizer_type: type, gather: Callable = _gather) -> None:
    """Install only at process initialization, not into a running training actor."""
    marker = "_ov2_optimizer_clock_patch"
    installed = getattr(cls, marker, None)
    if installed is not None:
        if cls.sharded_state_dict is not installed["save"] or cls.load_state_dict is not installed["load"]:
            raise OptimizerClockError("optimizer checkpoint methods changed after clock contract installation")
        if installed["optimizer_type"] is not optimizer_type or installed["gather"] is not gather:
            raise OptimizerClockError("optimizer clock contract reinstalled with incompatible implementation")
        return
    original_save = cls.sharded_state_dict
    original_load = cls.load_state_dict
    if hasattr(original_save, "__wrapped__") or hasattr(original_load, "__wrapped__"):
        raise OptimizerClockError("unrecognized pre-existing optimizer checkpoint wrapper")
    signature = inspect.signature(original_save)
    if tuple(signature.parameters) != ("self", "model_sharded_state_dict", "is_loading", "sharding_type"):
        raise OptimizerClockError("unrecognized DistributedOptimizer sharded checkpoint API")
    if tuple(inspect.signature(original_load).parameters) != ("self", "state_dict"):
        raise OptimizerClockError("unrecognized DistributedOptimizer restore API")

    initializing_attr = "_ov2_optimizer_clock_template_initializing"
    initializing_token = object()

    @functools.wraps(original_save)
    def save(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        if bound.arguments["is_loading"]:
            if hasattr(self, initializing_attr):
                raise OptimizerClockError("nested/concurrent optimizer template initialization")
            setattr(self, initializing_attr, initializing_token)
            try:
                return original_save(self, *args, **kwargs)
            finally:
                delattr(self, initializing_attr)
        state = original_save(self, *args, **kwargs)
        return canonical_save(self, state, optimizer_type, gather)

    @functools.wraps(original_load)
    def load(self, state_dict):
        # Only the original sharded-template builder's known internal allocation
        # call is exempt. Missing external marker/clock fields cannot bypass the
        # collective validation by resembling an ordinary state_dict.
        if getattr(self, initializing_attr, None) is initializing_token:
            if type(state_dict) is not dict or any(k in state_dict for k in ("param_state_sharding_type", "param_state", CONTRACT_KEY)):
                raise OptimizerClockError("external native state passed during internal initialization")
            return original_load(self, state_dict)
        validate_restore(self, state_dict, optimizer_type, gather)
        return original_load(self, state_dict)

    cls.sharded_state_dict = save
    cls.load_state_dict = load
    setattr(cls, marker, {"save": save, "load": load, "original_save": original_save,
                         "original_load": original_load, "optimizer_type": optimizer_type, "gather": gather})


def install_ov2_optimizer_clock_contract(args: Any) -> None:
    if not getattr(args, "use_distributed_optimizer", False):
        return
    if getattr(args, "optimizer", None) != "adam":
        raise OptimizerClockError("OV2 distributed optimizer clock contract currently supports Adam only")
    for name in ("tensor_model_parallel_size", "pipeline_model_parallel_size", "context_parallel_size", "expert_model_parallel_size"):
        if getattr(args, name, 1) != 1:
            raise OptimizerClockError("OV2 optimizer clock contract currently requires dense TP=PP=CP=EP=1")
    if getattr(args, "async_save", False):
        raise OptimizerClockError("OV2 optimizer clock contract requires synchronous checkpoint saves")
    if not getattr(args, "enable_gloo_process_groups", False):
        raise OptimizerClockError("OV2 optimizer clock contract requires enable_gloo_process_groups")
    from megatron.core.optimizer import Adam
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from transformer_engine.pytorch.optimizers import FusedAdam

    if Adam is not FusedAdam:
        raise OptimizerClockError("OV2 optimizer clock contract was not validated with this Adam implementation")
    patch_optimizer_class(DistributedOptimizer, FusedAdam)

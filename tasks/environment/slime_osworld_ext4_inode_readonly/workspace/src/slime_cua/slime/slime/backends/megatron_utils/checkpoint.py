import logging
import os
import re
from pathlib import Path

# TODO: may need to copy those 2 functions and do refactoring.
from megatron.training.checkpointing import load_checkpoint as _load_checkpoint_megatron
from megatron.training.checkpointing import save_checkpoint
from megatron.training.global_vars import get_args

try:
    # Here we patch out the `validate_non_overlapping_shards_metadata` in both functions
    # because it is really slow for large models with many shards.
    # TODO: find a less hacky way to do this.
    import torch.distributed as dist
    import torch.distributed._shard.sharding_spec as shard_spec
    from torch.distributed._shard.sharded_tensor import ShardedTensor
    from torch.distributed._shard.sharded_tensor.metadata import ShardedTensorMetadata
    from torch.distributed._shard.sharded_tensor.shard import Shard
    from torch.distributed._shard.sharded_tensor.utils import _parse_and_validate_remote_device
    from torch.distributed._shard.sharding_spec.api import EnumerableShardingSpec

    def __post_init__(self):
        pass

    EnumerableShardingSpec.__post_init__ = __post_init__

    @classmethod
    def _init_from_local_shards_and_global_metadata(  # type: ignore[override]
        cls,
        local_shards: list[Shard],
        sharded_tensor_metadata: ShardedTensorMetadata,
        process_group=None,
        init_rrefs=False,
        sharding_spec=None,
    ) -> ShardedTensor:
        """
        Initialize a ShardedTensor with local shards and a global
        ShardedTensorMetadata built on each rank.

        Warning: This API is experimental and subject to change. It does
                 not do cross rank validations, and fully rely on the user
                 for the correctness of sharded_tensor_metadata on each rank
        """
        process_group = cls._normalize_pg(process_group)
        current_rank = dist.get_rank()  # intentional to get global rank

        shards_metadata = sharded_tensor_metadata.shards_metadata

        local_shard_metadatas = []

        # collect local shard metadatas from the global sharded_tensor_metadata
        for shard_metadata in shards_metadata:  # type: ignore[attr-defined]
            rank, local_device = _parse_and_validate_remote_device(process_group, shard_metadata.placement)

            if current_rank == rank:
                local_shard_metadatas.append(shard_metadata)

        shards_metadata = sharded_tensor_metadata.shards_metadata
        tensor_properties = sharded_tensor_metadata.tensor_properties

        if sharding_spec is None:
            spec = shard_spec._infer_sharding_spec_from_shards_metadata(shards_metadata)
        else:
            spec = sharding_spec

        sharded_tensor = ShardedTensor.__new__(
            ShardedTensor,
            spec,
            sharded_tensor_metadata.size,
            dtype=tensor_properties.dtype,
            layout=tensor_properties.layout,
            pin_memory=tensor_properties.pin_memory,
            requires_grad=tensor_properties.requires_grad,
        )

        # done validation, add local_shards
        sharded_tensor._local_shards = local_shards
        sharded_tensor._prepare_init(process_group=process_group, init_rrefs=init_rrefs)

        # run post initialization, i.e. map registration, rpc initialization
        sharded_tensor._post_init()
        return sharded_tensor

    ShardedTensor._init_from_local_shards_and_global_metadata = _init_from_local_shards_and_global_metadata

except ImportError:
    pass

logger = logging.getLogger(__name__)

__all__ = ["save_checkpoint"]


def _install_zero_iteration_metadata_compat(load_path: str | Path) -> None:
    """Allow exact resume from Slime's first, zero-indexed rollout.

    Slime deliberately names the checkpoint written after rollout 0
    ``iter_0000000``.  Older Megatron revisions reject a tracker containing
    ``0`` because their pretraining loop is one-indexed.  All later checkpoint
    metadata is delegated unchanged to Megatron; only the exact scalar ``0``
    gets the zero-indexed Slime interpretation.
    """

    tracker = Path(load_path) / "latest_checkpointed_iteration.txt"
    if not tracker.is_file() or tracker.read_text(encoding="utf-8").strip() != "0":
        return

    import megatron.training.checkpointing as megatron_checkpointing

    current = megatron_checkpointing.read_metadata
    if getattr(current, "_slime_zero_iteration_compatible", False):
        return

    def read_metadata_allow_zero(tracker_filename):
        try:
            value = Path(tracker_filename).read_text(encoding="utf-8").strip()
        except OSError:
            value = None
        if value == "0":
            return 0, False
        return current(tracker_filename)

    read_metadata_allow_zero._slime_zero_iteration_compatible = True
    megatron_checkpointing.read_metadata = read_metadata_allow_zero


def _scheduler_group_key(group):
    return tuple(group.get(key, default) for key, default in (
        ("wd_mult", 1.0), ("lr_mult", 1.0),
        ("is_expert_parallel", False), ("is_decoupled_lr", False),
    ))


def _capture_scheduler_group_bounds(optimizer):
    """Keep constructor LR bounds before native optimizer restore overwrites them."""
    from collections import Counter
    groups = list(optimizer.param_groups)
    bounds = {}
    keys = []
    for group in groups:
        key = _scheduler_group_key(group)
        value = {name: group[name] for name in ("max_lr", "min_lr") if name in group}
        if key in bounds and bounds[key] != value:
            raise ValueError("Ambiguous optimizer LR bounds for one group signature")
        bounds[key] = value
        keys.append(key)
    return Counter(keys), bounds


def _restore_scheduler_group_bounds(optimizer, scheduler, captured):
    """Honor explicit scheduler override without changing moments or sample clock."""
    from collections import Counter
    import math
    groups = list(optimizer.param_groups)
    counts, bounds = captured
    if Counter(_scheduler_group_key(group) for group in groups) != counts:
        raise ValueError("Optimizer group signatures changed during scheduler override")
    # Validate every resulting LR before mutating any restored parameter group.
    plans = []
    for group in groups:
        desired = bounds[_scheduler_group_key(group)]
        view = dict(group)
        for name in ("max_lr", "min_lr"):
            view.pop(name, None)
        view.update(desired)
        lr = scheduler.get_lr(view) * view.get("lr_mult", 1.0)
        if not math.isfinite(lr) or lr < 0:
            raise ValueError("Invalid overridden optimizer group learning rate")
        plans.append((group, desired, lr))
    for group, desired, lr in plans:
        for name in ("max_lr", "min_lr"):
            group.pop(name, None)
        group.update(desired)
        group["lr"] = lr
    logger.info("Explicit scheduler override restored optimizer group LRs: %s", [lr for _, _, lr in plans])


def load_checkpoint(ddp_model, optimizer, opt_param_scheduler, checkpointing_context):
    # ref: how megatron `load_checkpoint` gets directory
    args = get_args()
    load_path = args.load

    assert Path(load_path).exists() and _is_dir_nonempty(
        load_path
    ), f"{args.load=} does not exist or is an empty directory. Did you specify the wrong folder?"

    _install_zero_iteration_metadata_compat(load_path)

    if _is_megatron_checkpoint(load_path):
        override_groups = (
            optimizer is not None and opt_param_scheduler is not None
            and getattr(args, "override_opt_param_scheduler", False)
            and not getattr(args, "no_load_optim", False)
            and not getattr(args, "finetune", False)
        )
        captured = _capture_scheduler_group_bounds(optimizer) if override_groups else None
        result = _load_checkpoint_megatron(
            ddp_model=ddp_model,
            optimizer=optimizer,
            opt_param_scheduler=opt_param_scheduler,
            checkpointing_context=checkpointing_context,
            skip_load_to_model_and_opt=False,
        )
        if captured is not None:
            _restore_scheduler_group_bounds(optimizer, opt_param_scheduler, captured)
        return result
    else:
        return _load_checkpoint_hf(
            ddp_model=ddp_model,
            optimizer=optimizer,
            args=args,
            load_path=load_path,
        )


def _is_megatron_checkpoint(path: str | Path) -> bool:
    return (Path(path) / "latest_checkpointed_iteration.txt").is_file() or bool(
        re.fullmatch(r"iter_\d{7}", Path(path).name)
    )


def _load_checkpoint_hf(ddp_model, optimizer, args, load_path: str):
    logger.info(f"Load checkpoint from HuggingFace model into Megatron (path={load_path})")
    from slime.backends.megatron_utils.hf_to_megatron import load_hf_weights

    load_hf_weights(args, ddp_model, load_path)

    # Copied from Megatron-core :: load_checkpoint (with simplifications)
    if (args.fp16 or args.bf16) and optimizer is not None:
        assert not args.load_main_params_from_ckpt
        optimizer.reload_model_params()

    # We can see `successfully loaded checkpoint from ... [ t 1/2, p 1/1 ] at iteration 0`
    # when loading Megatron, thus it is 0
    iteration = 0
    num_floating_point_operations_so_far = 0
    return iteration, num_floating_point_operations_so_far


def _is_dir_nonempty(path):
    with os.scandir(path) as it:
        return any(it)

from __future__ import annotations

import logging
import os
import socket
import time
from argparse import Namespace
from collections.abc import Callable, Iterator, Mapping, Sequence

import ray
import torch
import torch.distributed as dist
from megatron.core import mpu
from ray import ObjectRef
from ray.actor import ActorHandle
from tqdm import tqdm

from slime.utils import accelerator
from slime.utils.distributed_utils import get_gloo_group, init_process_group
from slime.utils.http_utils import _wrap_ipv6
from slime.utils.weight_fingerprint import tensor_fingerprint, manifest_digest

from ..megatron_to_hf import convert_to_hf
from . import next_logical_weight_version
from .common import all_gather_param, named_params_and_buffers

logger = logging.getLogger(__name__)


class UpdateWeightFromDistributed:
    """
    Update distributed engines through a device process group. Each PP rank: group "slime-pp_{pp_rank}",
    only DP=TP=0 transfers. Non-expert (TP) and expert (EP) params separate.
    Subclasses override ``_send_weights`` / ``_on_chunk`` to inject per-mode behaviour.
    """

    def __init__(
        self,
        args: Namespace,
        model: Sequence[torch.nn.Module],
        weights_getter: Callable[[], Mapping[str, torch.Tensor]],
        *,
        model_name: str,
        quantization_config: dict[str, int | str | list[str]] | None,
    ) -> None:
        """
        Initialize. Groups created in connect_rollout_engines.
        """
        self.args = args
        self.model = model
        self.model_name = model_name
        self.quantization_config = quantization_config
        self.weight_version = 0
        self._has_published_weight_version = False
        self._model_update_groups = None
        self.update_weight_metrics: dict[str, float] = {}
        self._content_verified = False
        self._verify_content_now = False
        self._content_manifest: list[dict] = []
        if getattr(args, "verify_initial_weight_content", False):
            dimensions = ("tensor_model_parallel_size", "pipeline_model_parallel_size", "expert_model_parallel_size")
            if quantization_config or any(getattr(args, k, 1) != 1 for k in dimensions):
                raise ValueError("Initial full content verification requires unquantized TP/PP/EP1")
            if args.update_weight_mode != "full" or args.update_weight_transport != "nccl":
                raise ValueError("Initial content verification requires full NCCL weight updates")

    def pop_metrics(self) -> dict[str, float]:
        """
        Return and clear ``update_weight_metrics``. Drained by the actor onto the rollout/step log.
        """
        out, self.update_weight_metrics = self.update_weight_metrics, {}
        return out

    def connect_rollout_engines(
        self,
        rollout_engines: Sequence[ActorHandle],
        rollout_engine_lock: ActorHandle,
        engine_gpu_counts: Sequence[int] | None = None,
        engine_gpu_offsets: Sequence[int] | None = None,
        engine_parallel_configs: Sequence[Mapping[str, object]] | None = None,
    ) -> None:
        """
        Create "slime-pp_{pp_rank}" if PP source (DP=TP=0). Lock prevents concurrent transfers.
        """
        self.rollout_engines = rollout_engines
        self.rollout_engine_lock = rollout_engine_lock
        self._engine_gpu_counts = engine_gpu_counts

        # For TP:
        #   1. AllGather parameters to rank 0
        #   2. Broadcast parameters from rank 0 to all sglang engines
        self._is_pp_src_rank = (
            mpu.get_data_parallel_rank(with_context_parallel=True) == 0 and mpu.get_tensor_model_parallel_rank() == 0
        )
        pp_rank = mpu.get_pipeline_model_parallel_rank()
        if self._is_pp_src_rank:
            suffix = os.environ.get("SLIME_WEIGHT_UPDATE_GROUP_SUFFIX", "").strip()
            prefix = f"slime-{suffix}" if suffix else "slime"
            self._group_name = f"{prefix}-pp_{pp_rank}"

        if self._is_pp_src_rank:
            if self._model_update_groups is not None:
                disconnect_rollout_engines_from_distributed(
                    self._group_name, self._model_update_groups, self.rollout_engines
                )
            self._model_update_groups = connect_rollout_engines_from_distributed(
                self.args,
                self._group_name,
                rollout_engines,
                engine_gpu_counts=engine_gpu_counts,
            )

    def disconnect_rollout_engines(self) -> None:
        if not getattr(self, "_is_pp_src_rank", False) or self._model_update_groups is None:
            return
        if bool(getattr(self.args, "rollout_external", False)):
            # Explicit NCCL communicator destruction across external SGLang
            # servers has repeatedly deadlocked after otherwise successful,
            # checkpointed jobs. Trainer actors are exiting and the production
            # launcher restarts the external serving fleet before reuse, so
            # process/fleet teardown owns this cleanup. Never turn successful
            # training into an unbounded shutdown wait.
            logger.warning(
                "Skipping explicit external weight-update group teardown for %s; "
                "trainer exit and serving-fleet restart own cleanup",
                self._group_name,
            )
            self._model_update_groups = None
            return
        disconnect_rollout_engines_from_distributed(self._group_name, self._model_update_groups, self.rollout_engines)
        self._model_update_groups = None

    @torch.no_grad()
    def update_weights(self) -> None:
        """
        Pause → flush → _send_weights → continue. Progress on PP source.
        """
        # SGLang's trace metadata must identify the logical actor policy, not
        # merely count transport calls. With a macro-policy rollout the actor
        # may take K optimizer steps between serving synchronizations. The
        # first push publishes start_rollout_id + 1 (the pre-step policy), and
        # later pushes advance by update_weights_interval. This preserves the
        # existing 1,2,3,... sequence when K=1 while allowing 1,6,11,... for a
        # five-step macro and 11,16,... when resuming at rollout 10.
        self._verify_content_now = bool(getattr(self.args, "verify_initial_weight_content", False)) and not self._content_verified
        self._content_manifest = []
        self._advance_weight_version()

        if dist.get_rank() == 0:
            ray.get([engine.pause_generation.remote() for engine in self.rollout_engines])
            ray.get([engine.flush_cache.remote() for engine in self.rollout_engines])

            # int4/fp4 pre_process
            if self.quantization_config and self.quantization_config["quant_method"] in ["compressed-tensors"]:
                post_process_weights(
                    restore_weights_before_load=True,
                    post_process_quantization=False,
                    rollout_engines=self.rollout_engines,
                )
        dist.barrier(group=get_gloo_group())
        pbar = tqdm(desc=f"[{self._group_name}] Update weights", total=0) if self._is_pp_src_rank else None
        self._send_weights(pbar)

        # Remain paused until actual loaded tensor contents match the actor
        # export. A correct version label is not a content attestation.
        if self._verify_content_now:
            self._verify_loaded_content()

        if dist.get_rank() == 0:
            # Do not expose the new behavior-policy label on the first bucket:
            # SGLang remains paused across the complete multi-chunk transfer,
            # then publishes the version only after every engine has installed
            # the full actor snapshot.
            ray.get(
                [
                    engine.commit_weight_version.remote(
                        str(self.weight_version)
                    )
                    for engine in self.rollout_engines
                ]
            )
            # int4/fp4 post_process
            if self.quantization_config and self.quantization_config["quant_method"] in ["compressed-tensors"]:
                post_process_weights(
                    restore_weights_before_load=False,
                    post_process_quantization=True,
                    rollout_engines=self.rollout_engines,
                )
            mixed_policy_episode = str(
                getattr(self.args, "polar_allow_mixed_policy_episode", False)
            ).strip().lower() in {"1", "true", "yes", "on"}
            if not mixed_policy_episode:
                ray.get([engine.continue_generation.remote() for engine in self.rollout_engines])
        dist.barrier(group=get_gloo_group())

    def _advance_weight_version(self) -> int:
        """Advance the externally visible logical behavior-policy label."""

        self.weight_version, self._has_published_weight_version = (
            next_logical_weight_version(
                self.weight_version,
                has_published=self._has_published_weight_version,
                start_rollout_id=int(getattr(self.args, "start_rollout_id", 0)),
                update_weights_interval=int(
                    getattr(self.args, "update_weights_interval", 1)
                ),
            )
        )
        return self.weight_version

    def _send_weights(self, pbar: tqdm | None) -> None:
        """
        Non-expert (TP) pass → barrier → expert (EP) pass → barrier. Each iterator
        yields broadcast-ready chunks (bucketing happens internally); subclasses
        override ``_on_chunk`` to inject per-chunk behaviour.
        """
        for chunk_iter in (self._iter_non_expert_chunks(), self._iter_expert_chunks()):
            for hf_chunk in chunk_iter:
                self._on_chunk(hf_chunk)
                self._update_bucket_weights_from_distributed(hf_chunk, pbar=pbar)
            dist.barrier(group=get_gloo_group())

    def _on_chunk(self, hf_chunk: list[tuple[str, torch.Tensor]]) -> None:
        """
        Collect initial actor-export hashes before releasing temporary tensors.
        """
        if self._verify_content_now:
            self._content_manifest.extend(tensor_fingerprint(name, tensor) for name, tensor in hf_chunk)

    def _verify_loaded_content(self) -> None:
        result = [None]
        if dist.get_rank() == 0:
            from slime.observability.lightweight_debug import append_lightweight_debug

            started = time.perf_counter()
            try:
                names = [x["name"] for x in self._content_manifest]
                if not names or len(set(names)) != len(names):
                    raise RuntimeError("Empty or duplicate actor export content manifest")
                reports = ray.get([
                    engine.verify_weight_content.remote(self._content_manifest)
                    for engine in self.rollout_engines
                ])
                if len(reports) != len(self.rollout_engines) or not all(r["status"] == "PASS" for r in reports):
                    raise RuntimeError("Incomplete serving content verification")
                digest = manifest_digest(self._content_manifest)
                if not all(r["manifest_sha256"] == digest for r in reports):
                    raise RuntimeError("Serving content manifest digest mismatch")
                result[0] = {"status": "PASS", "weight_version": str(self.weight_version),
                             "manifest_sha256": digest, "tensor_count": len(names),
                             "engines": reports, "manifest": self._content_manifest,
                             "elapsed_ms": (time.perf_counter() - started) * 1000}
            except Exception as exc:
                result[0] = {"status": "FAILED", "weight_version": str(self.weight_version),
                             "error": str(exc)[:2000]}
            append_lightweight_debug({"record_type": "serving_weight_content",
                                      "component": "slime_weight_updater", **result[0]})
        dist.broadcast_object_list(result, src=0, group=get_gloo_group())
        if result[0]["status"] != "PASS":
            raise RuntimeError(f"Initial serving weight content verification failed: {result[0]}")
        self._content_verified = True
        self._content_manifest = []

    def _iter_non_expert_chunks(self) -> Iterator[list[tuple[str, torch.Tensor]]]:
        """
        Yield broadcast-sized HF chunks of non-expert params: TP all-gather +
        HF convert per param, then bucket up to ``--update-weight-buffer-size``.
        Empty on non-PP-src ranks (they still join all_gather_param).
        """
        buffer_size = 0
        buffer: list[tuple[str, torch.Tensor]] = []
        for name, param in named_params_and_buffers(self.args, self.model):
            if ".experts." in name:
                continue
            param = all_gather_param(name, param)
            if not self._is_pp_src_rank:
                continue
            hf_chunk = convert_to_hf(self.args, self.model_name, name, param, self.quantization_config)
            chunk_bytes = sum(t.numel() * t.element_size() for _, t in hf_chunk)
            if buffer and buffer_size + chunk_bytes > self.args.update_weight_buffer_size:
                yield buffer
                buffer = []
                buffer_size = 0
            buffer.extend(hf_chunk)
            buffer_size += chunk_bytes
        if buffer:
            yield buffer

    def _iter_expert_chunks(self) -> Iterator[list[tuple[str, torch.Tensor]]]:
        """
        Yield one HF chunk per EP-weighted batch of expert params: TP gather +
        buffer until threshold, then EP gather + HF convert.
        """
        params = ((n, p) for n, p in named_params_and_buffers(self.args, self.model) if ".experts." in n)
        buffer_size = 0
        batch: list[tuple[str, torch.Tensor]] = []
        for name, param in params:
            param = all_gather_param(name, param)
            param_size = param.numel() * param.element_size()
            if (
                buffer_size + param_size
            ) * mpu.get_expert_model_parallel_world_size() > self.args.update_weight_buffer_size:
                hf_chunk = self._ep_gather_and_convert(batch)
                if hf_chunk:
                    yield hf_chunk
                batch = []
                buffer_size = 0
            batch.append((name, param))
            buffer_size += param_size
        if batch:
            hf_chunk = self._ep_gather_and_convert(batch)
            if hf_chunk:
                yield hf_chunk

    def _ep_gather_and_convert(self, named_tensors: list[tuple[str, torch.Tensor]]) -> list[tuple[str, torch.Tensor]]:
        """
        EP all-gather a buffered batch + HF convert on PP source. Returns HF tensors on
        PP source, [] elsewhere. Clears ``named_tensors``.
        """
        names = [name for name, _ in named_tensors]
        all_names = [None] * mpu.get_expert_model_parallel_world_size()
        dist.all_gather_object(all_names, names, group=mpu.get_expert_model_parallel_group())

        for names in all_names:
            assert len(named_tensors) == len(names), f"mismatch names length: {len(named_tensors)} != {len(names)}"

        all_gathered_params = [[] for _ in range(mpu.get_expert_model_parallel_world_size())]
        handles = []
        for i, (_name, param) in enumerate(named_tensors):
            params = [
                torch.empty_like(param.data, device=accelerator.current_device())
                for _ in range(mpu.get_expert_model_parallel_world_size())
            ]
            handle = dist.all_gather(params, param.data, group=mpu.get_expert_model_parallel_group(), async_op=True)
            handles.append(handle)
            for ep_rank, names in enumerate(all_names):
                all_gathered_params[ep_rank].append((names[i], params[ep_rank]))
        for handle in handles:
            handle.wait()

        named_tensors.clear()
        if not self._is_pp_src_rank:
            return []

        all_gathered_params = sum(all_gathered_params, [])
        converted_hf_tensors = []
        for name, param in all_gathered_params:
            converted_hf_tensors += convert_to_hf(self.args, self.model_name, name, param, self.quantization_config)
        return converted_hf_tensors

    def _update_bucket_weights_from_distributed(
        self,
        converted_named_tensors: list[tuple[str, torch.Tensor]],
        pbar: tqdm | None = None,
        load_format: str | None = None,
    ) -> None:
        """
        Lock → transfer → clear → unlock → pbar++. Lock prevents communication deadlock.
        """
        # Lock the rollout engines to prevent communication deadlock.
        acquired = False
        try:
            while not ray.get(self.rollout_engine_lock.acquire.remote()):
                time.sleep(0.1)
            acquired = True
            refs = update_weights_from_distributed(
                self._group_name,
                self._model_update_groups,
                None,
                self.rollout_engines,
                converted_named_tensors,
                load_format=load_format,
            )
            ray.get(refs)
            converted_named_tensors.clear()
        finally:
            # A failed HTTP/NCCL chunk must not poison the singleton lock for
            # every later recovery attempt. Serving remains generation-paused
            # and admission fails closed; releasing this coordination lock is
            # not the same as exposing the partial snapshot to inference.
            if acquired:
                ray.get(self.rollout_engine_lock.release.remote())
        pbar.update(1)


def connect_rollout_engines_from_distributed(
    args: Namespace,
    group_name: str,
    rollout_engines: Sequence[ActorHandle],
    engine_gpu_counts: Sequence[int] | None = None,
) -> dist.ProcessGroup:
    """
    Create a device process group: training rank 0 + all engine GPUs. Blocks until joined.

    ``engine_gpu_counts`` gives the number of GPUs per engine.  When engines
    have heterogeneous TP sizes (e.g. prefill TP=2, decode TP=4), each engine
    occupies a different number of ranks in the process group.
    """
    if engine_gpu_counts is None:
        engine_gpu_counts = [args.rollout_num_gpus_per_engine] * len(rollout_engines)

    master_address = ray._private.services.get_node_ip_address()
    with socket.socket() as sock:
        sock.bind(("", 0))
        master_port = sock.getsockname()[1]
    world_size = sum(engine_gpu_counts) + 1  # +1 for training rank 0

    # Compute cumulative rank offsets: engine i starts at cumulative[i] + 1.
    cumulative = [0]
    for c in engine_gpu_counts:
        cumulative.append(cumulative[-1] + c)

    backend = accelerator.weight_update_backend()
    refs = [
        engine.init_weights_update_group.remote(
            master_address=master_address,
            master_port=master_port,
            rank_offset=cumulative[i] + 1,
            world_size=world_size,
            group_name=group_name,
            backend=backend,
        )
        for i, engine in enumerate(rollout_engines)
    ]
    model_update_groups = init_process_group(
        backend=backend,
        init_method=f"tcp://{_wrap_ipv6(master_address)}:{master_port}",
        world_size=world_size,
        rank=0,
        group_name=group_name,
    )
    ray.get(refs)
    return model_update_groups


def disconnect_rollout_engines_from_distributed(group_name, model_update_groups, rollout_engines):
    """
    Destroy the weight-update process group on training and engines.
    """
    refs = [engine.destroy_weights_update_group.remote(group_name) for engine in rollout_engines]
    dist.destroy_process_group(model_update_groups)
    ray.get(refs)


def update_weights_from_distributed(
    group_name: str,
    group: dist.ProcessGroup,
    weight_version: int | None,
    rollout_engines: Sequence[ActorHandle],
    converted_named_tensors: Sequence[tuple[str, torch.Tensor]],
    load_format: str | None = None,
) -> list[ObjectRef]:
    """
    Send metadata through Ray and tensors through the configured transport.
    """
    refs = [
        engine.update_weights_from_distributed.remote(
            names=[name for name, _ in converted_named_tensors],
            dtypes=[param.dtype for _, param in converted_named_tensors],
            shapes=[param.shape for _, param in converted_named_tensors],
            group_name=group_name,
            weight_version=(
                None if weight_version is None else str(weight_version)
            ),
            load_format=load_format,
        )
        for engine in rollout_engines
    ]
    handles = []
    for _, param in converted_named_tensors:
        handles.append(dist.broadcast(param.data, 0, group=group, async_op=True))
    for handle in handles:
        handle.wait()

    return refs


def post_process_weights(
    restore_weights_before_load: bool,
    post_process_quantization: bool,
    rollout_engines: Sequence[ActorHandle],
):
    """
    Trigger post-process for int4/fp4 quantization on all rollout engines.
    """
    ray.get(
        [
            engine.post_process_weights.remote(
                restore_weights_before_load=restore_weights_before_load,
                post_process_quantization=post_process_quantization,
            )
            for engine in rollout_engines
        ]
    )

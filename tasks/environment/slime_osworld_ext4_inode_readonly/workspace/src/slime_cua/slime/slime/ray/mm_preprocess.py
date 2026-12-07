"""Node-local CPU preparation. Large prepared tensors never return to the manager."""

from __future__ import annotations

import logging
import os
import time
import uuid

import ray
import torch
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from slime.observability.lightweight_debug import append_lightweight_debug
from slime.observability.phase_timing import span as phase_span
from slime.ray.utils import add_default_ray_env_vars
from slime.utils.misc import Box
from slime.utils.mm_preprocess import (
    ByteLedger,
    _digest,
    chunk_bounds,
    chunk_weights,
    estimate_shard,
    materialize_shard,
    shard_key,
    validate_options,
    verify_spec,
)

logger = logging.getLogger(__name__)
MM_KEY = "multimodal_train_inputs"


class PreparedBox(Box):
    def __init__(self, inner, ready, key, spec_digest, node_id, ledger, lease):
        super().__init__(inner)
        self.ready = ready
        self.key = key
        self.spec_digest = spec_digest
        self.node_id = node_id
        self.ledger = ledger
        self.lease = lease


class PixelPreparationTicket:
    """Speculative resources, deliberately NOT a Box accepted by training."""
    def __init__(self, data, ready, key, spec_digest, node_id, ledger, lease):
        self.data, self.ready, self.key = data, ready, key
        self.spec_digest, self.node_id = spec_digest, node_id
        self.ledger, self.lease = ledger, lease
        self.bound = self.drained = self.released = False
        self.bound_box = None
        # exact identity check only: the private submitted shard, released at bind/discard.
        self.snapshot = None


class BoundPixelBox(PreparedBox):
    """Only created after the ordinary quality/Frontier commit path."""
    def __init__(self, metadata, ticket):
        super().__init__(metadata, ticket.ready, ticket.key, ticket.spec_digest,
                         ticket.node_id, ticket.ledger, ticket.lease)
        self.pixel_ref = ticket.data


class ChunkedPixelBox(PreparedBox):
    """One DP rank prepared as contiguous node-local chunks (--mm-preprocess-chunks-per-rank > 1).

    ``inner`` is the rank's chunk-free metadata; each entry of ``chunks`` is a
    PreparedBox owning exactly one worker result, receipt and byte lease. The
    consumer concatenates the chunk outputs in index order (merge_pixel_chunks).
    """
    def __init__(self, metadata, chunks, key, spec_digest, node_id, ledger):
        super().__init__(metadata, None, key, spec_digest, node_id, ledger, None)
        self.chunks = chunks


def _is_exact(key):
    return isinstance(key, dict) and isinstance(key.get("pixel_contract"), dict) \
        and key["pixel_contract"].get("identity_check") == "exact"


def _chunk_inputs(shard, start, end):
    part = {"tokens": shard["tokens"][start:end], "response_lengths": shard["response_lengths"][start:end]}
    if MM_KEY in shard:
        part[MM_KEY] = shard[MM_KEY][start:end]
    return part


def _ticket_inputs_match(ticket, shard, start, end):
    from slime.utils.early_mm import exact_shard_matches, input_digest
    if _is_exact(ticket.key):
        # Equality with the private snapshot this ticket's worker input was put from.
        return ticket.snapshot is not None and exact_shard_matches(ticket.snapshot, shard, start, end)
    return input_digest(_chunk_inputs(shard, start, end)) == ticket.key.get("pixel_input_digest")


def bind_pixels(ticket, shard):
    from slime.utils.early_mm import exact_shard_matches, input_digest
    with phase_span("bind_identity_check"):
        exact = _is_exact(ticket.key)
        if (ticket.bound or ticket.data is None or ticket.ready is None
                or (not exact and input_digest(shard) != ticket.key["pixel_input_digest"])
                or (exact and (ticket.snapshot is None or not exact_shard_matches(ticket.snapshot, shard)))
                or shard_key(ticket.key["run_id"], ticket.key["rollout_id"], ticket.key["dp_rank"], shard)["partition_digest"]
                   != ticket.key["partition_digest"]):
            raise ValueError("pixel ticket does not match committed inputs")
    metadata = dict(shard)
    metadata["_pixel_has_inputs"] = "multimodal_train_inputs" in metadata
    metadata.pop("multimodal_train_inputs", None)
    metadata["_pixel_key"] = ticket.key
    ref = ray.put(metadata)  # small metadata only; don't send expanded pixels to manager
    box = BoundPixelBox(ref, ticket)
    ticket.bound = True  # retain owner until whole generate returns; discard can still drain partial binds
    ticket.bound_box = box
    ticket.snapshot = None
    return box


def bind_pixel_chunks(tickets, shard):
    """Chunked bind_pixels: every chunk ticket of one rank must match, then all bind at once."""
    with phase_span("bind_identity_check"):
        n, pos = len(shard["tokens"]), 0
        first = tickets[0] if tickets else None
        first_key = first.key if first is not None and isinstance(first.key, dict) else {}
        for index, ticket in enumerate(tickets):
            key = ticket.key if isinstance(ticket.key, dict) else {}
            chunk = key.get("chunk") if isinstance(key.get("chunk"), dict) else {}
            end = chunk.get("end")
            if (ticket.bound or ticket.data is None or ticket.ready is None or type(end) is not int
                    or chunk.get("index") != index or chunk.get("count") != len(tickets)
                    or chunk.get("start") != pos or not pos <= end <= n
                    or key.get("sample_count") != end - pos or ticket.node_id != first.node_id
                    or any(key.get(k) != first_key.get(k) for k in ("run_id", "rollout_id", "dp_rank", "pixel_contract"))
                    or "pixel_contract" not in key
                    or _digest(shard["partition"][pos:end]) != key.get("partition_digest")
                    or not _ticket_inputs_match(ticket, shard, pos, end)):
                raise ValueError("pixel ticket does not match committed inputs")
            pos = end
        if first is None or pos != n or len(shard["partition"]) != n:
            raise ValueError("pixel ticket does not match committed inputs")
    has_inputs = MM_KEY in shard
    metadata = {k: v for k, v in shard.items() if k != MM_KEY}
    rank_key = {"run_id": first.key["run_id"], "rollout_id": first.key["rollout_id"],
                "dp_rank": first.key["dp_rank"], "partition_digest": _digest(shard["partition"]),
                "sample_count": n, "chunk_count": len(tickets), "pixel_contract": first.key["pixel_contract"]}
    metadata["_pixel_chunks"] = {
        "key": rank_key, "chunk_keys": [t.key for t in tickets], "has_inputs": has_inputs,
        # Same final key order as the unchunked early path (inputs appended last).
        "order": [k for k in shard if k != MM_KEY] + ([MM_KEY] if has_inputs else []),
    }
    ref = ray.put(metadata)  # small metadata only
    chunks = [PreparedBox(t.data, t.ready, t.key, t.spec_digest, t.node_id, t.ledger, t.lease) for t in tickets]
    box = ChunkedPixelBox(ref, chunks, rank_key, first.spec_digest, first.node_id, first.ledger)
    for ticket, chunk in zip(tickets, chunks, strict=True):
        ticket.bound = True
        ticket.bound_box = chunk  # discard clears this alias before refunding the chunk's lease
        ticket.snapshot = None
    return box


def merge_pixels(box, metadata, dp_rank):
    from slime.utils.early_mm import _vector
    if (box.key["dp_rank"] != dp_rank or metadata.get("_pixel_key") != box.key
            or ray.get_runtime_context().get_node_id() != box.node_id):
        raise ValueError("bound pixels have wrong rank/node/commit identity")
    sidecar = ray.get(box.pixel_ref)
    if (sidecar.get("_pixel_key") != box.key or sidecar["partition"] != metadata["partition"]
            or sidecar["response_lengths"] != metadata["response_lengths"]
            or [_vector(v) for v in sidecar["tokens"]] != [_vector(v) for v in metadata["tokens"]]):
        raise ValueError("pixel sidecar does not match committed metadata")
    if metadata.pop("_pixel_has_inputs"):
        metadata["multimodal_train_inputs"] = sidecar["multimodal_train_inputs"]
    elif any(item is not None for item in sidecar["multimodal_train_inputs"]):
        raise ValueError("text-only commit received multimodal inputs")
    metadata.pop("_pixel_key")
    return metadata


def _same_tokens(left, right):
    from slime.utils.early_mm import _vector
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
                return False
        elif _vector(a) != _vector(b):
            return False
    return True


def merge_pixel_chunks(box, metadata, dp_rank):
    """Consumer side of ChunkedPixelBox: concatenate chunk outputs in index order."""
    info = metadata.get("_pixel_chunks")
    chunks = box.chunks or []
    if (not isinstance(info, dict) or info.get("key") != box.key or box.key["dp_rank"] != dp_rank
            or ray.get_runtime_context().get_node_id() != box.node_id or not chunks
            or info.get("chunk_keys") != [chunk.key for chunk in chunks]
            or any(chunk.inner is None or chunk.node_id != box.node_id for chunk in chunks)):
        raise ValueError("chunked pixels have wrong rank/node/commit identity")
    parts = ray.get([chunk.inner for chunk in chunks])
    merged, pos, n = [], 0, len(metadata["partition"])
    for chunk, part in zip(chunks, parts, strict=True):
        bounds = chunk.key["chunk"]
        start, end = bounds["start"], bounds["end"]
        values = part.get(MM_KEY)
        values = [None] * (end - start) if values is None else values
        if (start != pos or not start <= end <= n or part.get("_pixel_chunk") != bounds
                or ("pixel_contract" in chunk.key and part.get("_pixel_key") != chunk.key)
                or len(values) != end - start
                or part["partition"] != metadata["partition"][start:end]
                or part["response_lengths"] != metadata["response_lengths"][start:end]
                or not _same_tokens(part["tokens"], metadata["tokens"][start:end])):
            raise ValueError("pixel chunk does not match committed metadata")
        merged.extend(values)
        pos = end
    order = info.get("order")
    metadata.pop("_pixel_chunks")
    expected_keys = set(metadata) | ({MM_KEY} if info.get("has_inputs") else set())
    if pos != n or not isinstance(order, list) or set(order) != expected_keys or len(order) != len(expected_keys):
        raise ValueError("pixel chunks do not cover committed metadata")
    if info["has_inputs"]:
        metadata[MM_KEY] = merged
        return {key: metadata[key] for key in order}
    if any(item is not None for item in merged):
        raise ValueError("text-only commit received multimodal inputs")
    return {key: metadata[key] for key in order}


def discard_pixel_tickets(tickets, timeout):
    """Drain every producer before refunding. Timeout means no unsafe reuse."""
    deadline = time.monotonic() + timeout
    for ticket in tickets:
        if ticket.released:
            continue
        if not ticket.drained:
            try:
                ray.get(ticket.ready, timeout=max(0.001, deadline - time.monotonic()))
            except ray.exceptions.RayTaskError:
                pass  # prepare method returned an error: producer has finished
            # RayActorError includes ActorUnavailableError: execution is unknown.
            # On timeout/unavailability retain ownership; never refund a live producer.
            ticket.drained = True
            ticket.data = None
            ticket.snapshot = None
            if ticket.bound_box is not None:
                # A failed later rank can leave this box in an exception's
                # _split_train_data_by_dp frame. Clear aliases BEFORE refunds.
                ticket.bound_box.pixel_ref = None
                ticket.bound_box._inner = None
                ticket.bound_box.ready = None
                ticket.bound_box = None
        # Keep release-pending state even if this RPC fails after remote success.
        # Ledger release is idempotent; a retry must not silently skip this lease.
        ray.get(ticket.ledger.release.remote(ticket.lease), timeout=max(0.001, deadline - time.monotonic()))
        ticket.ready = None
        ticket.released = True


def _emit_prepare_timing(key, status, started, key_checked, estimated, reserve_done, materialized):
    """Additive per-shard breakdown of CpuPreprocessWorker.prepare; never raises."""
    try:
        chunk = key.get("chunk") or {}
        append_lightweight_debug({
            "record_type": "cpu_preprocess_phase_timing", "component": "cpu_preprocess_worker",
            "rollout_id": key.get("rollout_id"), "dp_rank": key.get("dp_rank"),
            "chunk_index": chunk.get("index"), "chunk_count": chunk.get("count"),
            "sample_count": key.get("sample_count"), "early": "pixel_contract" in key, "status": status,
            "identity_check": (key.get("pixel_contract") or {}).get("identity_check", "digest"),
            "timing_ms": {
                "key_check": (key_checked - started) * 1000.0,
                "estimate_verify": (estimated - key_checked) * 1000.0,
                "reserve": (reserve_done - estimated) * 1000.0,
                "materialize": (materialized - reserve_done) * 1000.0,
                "package": (time.perf_counter() - materialized) * 1000.0,
                "total": (time.perf_counter() - started) * 1000.0,
            },
        })
    except Exception:
        logger.debug("CPU preprocessing phase telemetry failed", exc_info=True)


@ray.remote(num_cpus=0, num_gpus=0, max_restarts=0, max_task_retries=0)
class NodeByteLedger:
    def __init__(self, limit):
        self.ledger = ByteLedger(limit)

    def reserve(self, lease, amount, rollout_id):
        return self.ledger.reserve(lease, amount, rollout_id)

    def release(self, lease):
        return self.ledger.release(lease)

    def stats(self):
        return self.ledger.stats()


@ray.remote(num_cpus=1, num_gpus=0, max_restarts=0, max_task_retries=0)
class CpuPreprocessWorker:
    def __init__(self, spec, node_id, ledger, overflow, timeout):
        if ray.get_runtime_context().get_node_id() != node_id:
            raise RuntimeError("preprocessing worker placed on the wrong node")
        if torch.cuda.is_initialized() or ray.get_gpu_ids():
            raise RuntimeError("preprocessing worker must be CPU-only")
        torch.set_num_threads(1)
        verify_spec(spec)
        self.spec, self.node_id, self.ledger = spec, node_id, ledger
        self.overflow, self.timeout = overflow, timeout

    def ping(self):
        return {
            "node_id": self.node_id, "spec_digest": self.spec["digest"], "cuda": torch.cuda.is_initialized(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "aiak_shims": os.environ.get("SLIME_CUA_ENABLE_AIAK_SHIMS"),
        }

    @ray.method(num_returns=2)
    def prepare(self, shard, key, lease):
        started = time.perf_counter()
        if shard_key(key["run_id"], key["rollout_id"], key["dp_rank"], shard) != key:
            raise ValueError("preprocessing shard identity mismatch")
        key_checked = time.perf_counter()
        estimate = estimate_shard(shard, self.spec)
        estimated = time.perf_counter()
        reserved = False
        reason = estimate["reason"]
        try:
            if reason is None:
                reserved = ray.get(
                    self.ledger.reserve.remote(lease, estimate["reservation_bytes"], key["rollout_id"]),
                    timeout=self.timeout,
                )
                if not reserved:
                    reason = "byte_or_prefetch_budget"
            reserve_done = time.perf_counter()
            if reason is not None:
                if reason != "no_lazy_inputs" and self.overflow == "error":
                    raise MemoryError(f"CPU preprocessing cannot reserve complete shard: {reason}")
                result, status = shard, "lazy_fallback" if reason != "no_lazy_inputs" else "passthrough"
            else:
                result, status = materialize_shard(shard, self.spec), "prepared"
            materialized = time.perf_counter()
            if "pixel_contract" in key:
                result = dict(result)
                result["_pixel_key"] = key
            receipt = {
                "status": status, "reason": reason, "key": key,
                "node_id": self.node_id, "spec_digest": self.spec["digest"],
                "lease": lease, "reserved": reserved, **estimate,
                "prepare_wall_seconds": time.perf_counter() - started,
                "cuda_initialized": torch.cuda.is_initialized(),
            }
            # Keep the fallback reason (estimate.reason is None for budget overflow).
            receipt["reason"] = reason
            append_lightweight_debug({"record_type": "cpu_preprocess_ready", "component": "cpu_preprocess_worker", **receipt})
            _emit_prepare_timing(key, status, started, key_checked, estimated, reserve_done, materialized)
            return result, receipt
        except BaseException:
            # Failure has no usable result. Successful results stay charged
            # until ALL training consumers finish, not merely until this task returns.
            if reserved:
                ray.get(self.ledger.release.remote(lease), timeout=self.timeout)
            raise


class CpuPreprocessDispatcher:
    """Owned by one RolloutManager, with separate nonblocking node ledgers."""

    def __init__(self, args, descriptors):
        validate_options(args)
        self.timeout = args.mm_preprocess_timeout
        self.run_id = uuid.uuid4().hex
        self.workers, self.ledgers, self.mapping = [], [], {}
        # Chunked mode only: per rank, the node-local worker for each chunk index.
        self.chunks_per_rank = getattr(args, "mm_preprocess_chunks_per_rank", 1)
        self.chunk_mapping = {}
        worker_cpus = getattr(args, "mm_preprocess_worker_num_cpus", None)
        self.closed = False
        if not descriptors or sorted(x["dp_rank"] for x in descriptors) != list(range(len(descriptors))):
            raise ValueError("CPU preprocessing requires exactly one consumer per DP rank")
        if any(any(x[k] != 1 for k in ("tp_size", "pp_size", "cp_size")) for x in descriptors):
            raise ValueError("CPU preprocessing v1 requires TP=PP=CP=1")
        self.spec = descriptors[0]["spec"]
        verify_spec(self.spec)  # manager's producer must have the same processor contract
        if any(x["spec"] != self.spec for x in descriptors):
            raise ValueError("training actors have different preprocessing specifications")
        grouped = {}
        for item in descriptors:
            grouped.setdefault(item["node_id"], []).append(item)
        nodes = {x["NodeID"]: x for x in ray.nodes() if x["Alive"]}
        env = add_default_ray_env_vars({
            **self.spec["env"], "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            # Override inherited job-level GPU visibility and Megatron/TE
            # sitecustomize bootstrap before the CPU interpreter imports code.
            "CUDA_VISIBLE_DEVICES": "", "SLIME_CUA_ENABLE_AIAK_SHIMS": "0",
        })
        try:
            for node_id, consumers in grouped.items():
                # K chunks per rank can keep up to ranks*K workers busy; K=1 is the original cap.
                count = min(args.mm_preprocess_workers_per_node, len(consumers) * self.chunks_per_rank)
                needed = count if worker_cpus is None else count * worker_cpus
                if node_id not in nodes or nodes[node_id]["Resources"].get("CPU", 0) < needed:
                    raise ValueError("insufficient registered CPU resources for preprocessing workers")
                strategy = NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
                ledger = NodeByteLedger.options(
                    scheduling_strategy=strategy, runtime_env={"env_vars": env},
                ).remote(args.mm_preprocess_max_bytes_per_node)
                self.ledgers.append(ledger)
                local = []
                worker_options = {"scheduling_strategy": strategy, "runtime_env": {"env_vars": env}}
                if worker_cpus is not None:
                    worker_options["num_cpus"] = worker_cpus
                for _ in range(count):
                    worker = CpuPreprocessWorker.options(**worker_options).remote(
                        self.spec, node_id, ledger, args.mm_preprocess_overflow_policy, self.timeout)
                    local.append(worker)
                    self.workers.append(worker)
                for i, desc in enumerate(sorted(consumers, key=lambda x: x["dp_rank"])):
                    self.mapping[desc["dp_rank"]] = (local[i % count], ledger, node_id)
                    if self.chunks_per_rank > 1:
                        # Chunk slot i*K+c round-robins over the node's workers, so one
                        # rank's chunks run on distinct workers whenever count allows.
                        self.chunk_mapping[desc["dp_rank"]] = [
                            (local[(i * self.chunks_per_rank + c) % count], ledger, node_id)
                            for c in range(self.chunks_per_rank)
                        ]
            # A finite startup wait also catches unavailable CPU credits outside
            # GPU placement groups; never queue forever in an occupied GPU bundle.
            pings = ray.get([x.ping.remote() for x in self.workers], timeout=self.timeout)
            if any(
                x["cuda"] or x["spec_digest"] != self.spec["digest"]
                or x["cuda_visible_devices"] != "" or x["aiak_shims"] != "0"
                for x in pings
            ):
                raise RuntimeError("CPU worker startup validation failed")
        except BaseException:
            self.close()
            raise

    def submit(self, rollout_id, dp_rank, shard, raw_ref):
        if self.closed:
            raise RuntimeError("CPU preprocessing dispatcher is closed")
        worker, ledger, node_id = self.mapping[dp_rank]
        key = shard_key(self.run_id, rollout_id, dp_rank, shard)
        lease = f"{self.run_id}:{rollout_id}:{dp_rank}"
        data, ready = worker.prepare.remote(raw_ref, key, lease)
        return PreparedBox(data, ready, key, self.spec["digest"], node_id, ledger, lease)

    def _chunk_target(self, dp_rank, index):
        targets = (getattr(self, "chunk_mapping", None) or {}).get(dp_rank)
        return targets[index % len(targets)] if targets else self.mapping[dp_rank]

    def submit_pixels(self, rollout_id, dp_rank, shard, contract):
        if self.closed:
            raise RuntimeError("CPU preprocessing dispatcher is closed")
        chunk = shard.get("_pixel_chunk")
        worker, ledger, node_id = self.mapping[dp_rank] if chunk is None else self._chunk_target(dp_rank, chunk["index"])
        snapshot = shard
        shard = {**shard, "_pixel_contract": contract}
        with phase_span("submit_key"):
            key = shard_key(self.run_id, rollout_id, dp_rank, shard)
        lease = f"{self.run_id}:{rollout_id}:{dp_rank}:pixels:{contract['nonce']}"
        if chunk is not None:
            lease = f"{lease}:chunk{chunk['index']}"
        with phase_span("submit_ray_put"):
            raw_ref = ray.put(shard)
        data, ready = worker.prepare.remote(raw_ref, key, lease)
        ticket = PixelPreparationTicket(data, ready, key, self.spec["digest"], node_id, ledger, lease)
        if contract.get("identity_check") == "exact":
            # Private snapshot the worker input was put from (never mutated); bind compares
            # the committed shard against it exactly, then releases it.
            ticket.snapshot = snapshot
        return ticket

    def submit_chunks(self, rollout_id, dp_rank, rollout_data, chunks):
        """Miss-path ``submit`` for K > 1: one worker task and byte lease per contiguous chunk."""
        if self.closed:
            raise RuntimeError("CPU preprocessing dispatcher is closed")
        _, ledger, node_id = self.mapping[dp_rank]
        has_inputs = MM_KEY in rollout_data
        n = len(rollout_data["tokens"])
        bounds = chunk_bounds(chunk_weights(rollout_data), chunks) if has_inputs else [(0, n)]
        rank_key = shard_key(self.run_id, rollout_id, dp_rank, rollout_data)
        rank_key["chunk_count"] = len(bounds)
        boxes = []
        for index, (start, end) in enumerate(bounds):
            chunk = {k: rollout_data[k][start:end] for k in ("partition", "tokens", "response_lengths", MM_KEY)
                     if k in rollout_data}
            chunk["_pixel_chunk"] = {"index": index, "count": len(bounds), "start": start, "end": end}
            worker, chunk_ledger, chunk_node = self._chunk_target(dp_rank, index)
            key = shard_key(self.run_id, rollout_id, dp_rank, chunk)
            lease = f"{self.run_id}:{rollout_id}:{dp_rank}:chunk{index}"
            with phase_span("submit_ray_put"):
                raw_ref = ray.put(chunk)
            data, ready = worker.prepare.remote(raw_ref, key, lease)
            boxes.append(PreparedBox(data, ready, key, self.spec["digest"], chunk_node, chunk_ledger, lease))
        metadata = {k: v for k, v in rollout_data.items() if k != MM_KEY}
        metadata["_pixel_chunks"] = {"key": rank_key, "chunk_keys": [box.key for box in boxes],
                                     "has_inputs": has_inputs, "order": list(rollout_data)}
        with phase_span("submit_ray_put"):
            ref = ray.put(metadata)
        return ChunkedPixelBox(ref, boxes, rank_key, self.spec["digest"], node_id, ledger)

    def close(self):
        self.closed = True
        # Stop only actors created by this dispatcher, never trainers/servers.
        for actor in self.workers + self.ledgers:
            try:
                ray.kill(actor, no_restart=True)
            except Exception:
                logger.exception("Failed to stop an owned CPU preprocessing actor")
        self.workers.clear()
        self.ledgers.clear()
        self.mapping.clear()
        if getattr(self, "chunk_mapping", None):
            self.chunk_mapping.clear()


def wait_prepared_shards(refs, rollout_id, timeout, run_id=None):
    """Wait for tiny receipts only, BEFORE any rank enters GPU collectives."""
    boxes = [x for x in refs if isinstance(x, PreparedBox)]
    if not boxes:
        raise ValueError("node-prefetch requires prepared DP tickets")
    if len(boxes) != len(refs) or [x.key["dp_rank"] for x in boxes] != list(range(len(boxes))):
        raise ValueError("incomplete prepared DP ticket set")
    if len({x.key["run_id"] for x in boxes}) != 1:
        raise ValueError("mixed preprocessing run incarnations")
    if run_id is not None and any(x.key["run_id"] != run_id for x in boxes):
        raise ValueError("stale preprocessing ticket from another run")
    started = time.perf_counter()
    chunked = [isinstance(x, ChunkedPixelBox) for x in boxes]
    if any(chunked):
        if not all(chunked):
            raise ValueError("incomplete prepared DP ticket set")
        return _wait_prepared_chunks(boxes, rollout_id, timeout, started)
    receipts = ray.get([x.ready for x in boxes], timeout=timeout)
    for box, receipt in zip(boxes, receipts, strict=True):
        if (
            box.key["rollout_id"] != rollout_id or receipt["key"] != box.key
            or receipt["spec_digest"] != box.spec_digest or receipt["node_id"] != box.node_id
            or receipt["lease"] != box.lease or receipt["cuda_initialized"]
            or receipt["status"] not in {"prepared", "lazy_fallback", "passthrough"}
            or (receipt["status"] == "prepared" and not receipt["reserved"])
        ):
            raise ValueError("invalid CPU-ready receipt")
    append_lightweight_debug({
        "record_type": "cpu_preprocess_wait", "component": "slime_async_driver", "rollout_id": rollout_id,
        "wait_seconds": time.perf_counter() - started,
        "prepared_shards": sum(x["status"] == "prepared" for x in receipts),
        "fallback_shards": sum(x["status"] == "lazy_fallback" for x in receipts),
        "reserved_bytes": sum(x["reservation_bytes"] for x in receipts if x["reserved"]),
    })
    return receipts


def _wait_prepared_chunks(boxes, rollout_id, timeout, started):
    """wait_prepared_shards for ChunkedPixelBox: every chunk receipt is validated like a shard's."""
    flat = []
    for box in boxes:
        if not box.chunks:
            raise ValueError("incomplete prepared DP ticket set")
        for index, chunk in enumerate(box.chunks):
            key = chunk.key
            if (not isinstance(key.get("chunk"), dict) or key["chunk"].get("index") != index
                    or key["chunk"].get("count") != len(box.chunks) or chunk.node_id != box.node_id
                    or any(key.get(k) != box.key[k] for k in ("run_id", "rollout_id", "dp_rank"))):
                raise ValueError("incomplete prepared DP ticket set")
            flat.append(chunk)
    receipts = ray.get([x.ready for x in flat], timeout=timeout)
    for chunk, receipt in zip(flat, receipts, strict=True):
        if (
            chunk.key["rollout_id"] != rollout_id or receipt["key"] != chunk.key
            or receipt["spec_digest"] != chunk.spec_digest or receipt["node_id"] != chunk.node_id
            or receipt["lease"] != chunk.lease or receipt["cuda_initialized"]
            or receipt["status"] not in {"prepared", "lazy_fallback", "passthrough"}
            or (receipt["status"] == "prepared" and not receipt["reserved"])
        ):
            raise ValueError("invalid CPU-ready receipt")
    by_rank, pos = [], 0
    for box in boxes:
        by_rank.append(receipts[pos:pos + len(box.chunks)])
        pos += len(box.chunks)
    wait_seconds = time.perf_counter() - started
    # Existing record keeps its per-DP-shard meaning: a rank is prepared iff all its chunks are.
    append_lightweight_debug({
        "record_type": "cpu_preprocess_wait", "component": "slime_async_driver", "rollout_id": rollout_id,
        "wait_seconds": wait_seconds,
        "prepared_shards": sum(all(x["status"] == "prepared" for x in rank) for rank in by_rank),
        "fallback_shards": sum(any(x["status"] == "lazy_fallback" for x in rank) for rank in by_rank),
        "reserved_bytes": sum(x["reservation_bytes"] for x in receipts if x["reserved"]),
    })
    append_lightweight_debug({
        "record_type": "cpu_preprocess_chunk_wait", "component": "slime_async_driver", "rollout_id": rollout_id,
        "wait_seconds": wait_seconds, "ranks": len(boxes), "chunks": len(receipts),
        "prepared_chunks": sum(x["status"] == "prepared" for x in receipts),
        "fallback_chunks": sum(x["status"] == "lazy_fallback" for x in receipts),
        "max_chunk_prepare_wall_seconds": max((x.get("prepare_wall_seconds", 0.0) for x in receipts), default=0.0),
    })
    return receipts


def release_prepared_shards(refs, timeout):
    """Called only after all consumers returned successfully, not on partial failure."""
    calls = []
    for box in refs:
        if isinstance(box, PreparedBox):
            # Remove local large-result references before returning byte credits.
            box._inner = None
            box.ready = None
            if isinstance(box, BoundPixelBox):
                box.pixel_ref = None
            if isinstance(box, ChunkedPixelBox):
                for chunk in box.chunks or ():
                    chunk._inner = None
                    chunk.ready = None
                    calls.append(chunk.ledger.release.remote(chunk.lease))
                continue
            calls.append(box.ledger.release.remote(box.lease))
    if calls:
        ray.get(calls, timeout=timeout)

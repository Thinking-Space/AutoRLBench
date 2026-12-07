import importlib
import itertools
import logging
import os
import time
import threading
import uuid
from typing import Any

import ray
import torch

from slime.backends.sglang_utils.deployment import start_rollout_servers
from slime.observability import logging_utils
from slime.observability.logging_utils import configure_logger, init_tracking
from slime.observability.lightweight_debug import (
    append_lightweight_debug,
    build_rollout_group_records,
)
from slime.observability.rollout_data_utils import (
    load_debug_rollout_data,
    save_debug_rollout_data,
    tensorize_rollout_data_for_training,
    validate_rollout_id_annotated,
    validate_rollout_routed_experts_for_replay,
)
from slime.observability.rollout_metrics import log_eval_rollout_data, log_rollout_data
from slime.rollout.base_types import call_rollout_fn
from slime.rollout.sample_hooks import set_current_rollout_id
from slime.utils.data import get_source
from slime.utils.dp_schedule import build_dp_schedule
from slime.utils.health_monitor import RolloutHealthMonitor
from slime.utils.http_utils import init_http_client
from slime.utils.misc import Box, load_function
from slime.utils.types import Sample

from .utils import Lock, add_default_ray_env_vars

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


def _lightweight_scalar_metrics(metrics: dict[str, Any] | None) -> dict[str, float | int | bool]:
    """Keep only bounded scalar rollout metrics in the JSONL event."""

    if not metrics:
        return {}
    return {
        str(key): value
        for key, value in metrics.items()
        if isinstance(value, (bool, int, float))
    }


@ray.remote
class RolloutManager:
    """The class to run rollout and convert rollout data to training data."""

    def __init__(self, args, pg):
        configure_logger()

        self.pg = pg
        self.args = args
        self._cpu_preprocessor = None
        self._early_pixels = None
        self._pixel_transaction = None
        self._generation_lock = threading.Lock()
        from slime.utils.mm_preprocess import enabled

        if enabled(args):
            # Metadata only: retain compressed images, never producer pixels.
            os.environ["SLIME_BRIDGE_CPU_PREPROCESS_METADATA"] = "1"

        rollout_init_handles: list[Any] = []
        if self.args.debug_train_only:
            self.servers: dict[str, Any] = {}
        else:
            init_http_client(args)
            self.servers, rollout_init_handles = start_rollout_servers(args, pg)

        data_source_cls = load_function(self.args.data_source_path)
        self.data_source = data_source_cls(args)

        self.generate_rollout = load_function(self.args.rollout_function_path)
        self.eval_generate_rollout = load_function(self.args.eval_function_path)
        # Rollout implementations may expose optional lifecycle hooks next to
        # their generate function.  These are invoked by the driver immediately
        # around a *real* serving-weight update, not when a rollout batch merely
        # becomes ready for training.
        rollout_module = importlib.import_module(self.generate_rollout.__module__)
        self.policy_update_hooks = {
            name: getattr(rollout_module, name, None)
            for name in (
                "prepare_policy_update",
                "commit_policy_update",
                "finish_policy_update",
                "abort_policy_update",
            )
        }
        self.custom_reward_post_process_func = None
        if self.args.custom_reward_post_process_path is not None:
            self.custom_reward_post_process_func = load_function(self.args.custom_reward_post_process_path)
        self.custom_convert_samples_to_train_data_func = None
        if self.args.custom_convert_samples_to_train_data_path is not None:
            self.custom_convert_samples_to_train_data_func = load_function(
                self.args.custom_convert_samples_to_train_data_path
            )
        logger.info(f"import {self.args.rollout_function_path} as generate_rollout function.")
        logger.info(f"import {self.args.eval_function_path} as eval_generate_rollout function.")

        if rollout_init_handles:
            ray.get(rollout_init_handles)

        init_tracking(args, primary=False)
        self.rollout_engine_lock = Lock.options(
            num_cpus=1,
            num_gpus=0,
            runtime_env={"env_vars": add_default_ray_env_vars()},
        ).remote()
        self.rollout_id = -1

        self._health_monitors = []
        if not self.args.debug_train_only and self.args.use_fault_tolerance:
            for srv in self.servers.values():
                for group in srv.server_groups:
                    monitor = RolloutHealthMonitor(group, args)
                    monitor.start()
                    self._health_monitors.append(monitor)
            self._ci_fault_injection_pending = self.args.ci_test  # Flag for CI fault injection

    def _try_ci_fault_injection(self):
        """Try to inject fault during generate (when health monitor is running)."""
        if not self._ci_fault_injection_pending:
            return

        # Only inject fault once
        self._ci_fault_injection_pending = False

        if (
            self.server
            and self.server.server_groups
            and self.server.server_groups[0].all_engines
            and self.server.server_groups[0].all_engines[0]
        ):
            logger.info("CI Fault Injection: Simulating crash on engine 0 during generate")
            try:
                # This will cause the ray actor to exit
                self.server.server_groups[0].all_engines[0].simulate_crash.remote()
                # Wait for health monitor to detect the crash and mark engine as None
                # health_check_interval + health_check_timeout + buffer
                wait_time = self.args.rollout_health_check_interval + self.args.rollout_health_check_timeout + 5
                logger.info(f"CI Fault Injection: Waiting {wait_time}s for health monitor to detect crash")
                time.sleep(wait_time)
            except Exception as e:
                logger.warning(f"CI Fault Injection failed: {e}")

    def dispose(self):
        self.close_cpu_preprocess()
        for monitor in self._health_monitors:
            monitor.stop()
        logging_utils.finish_tracking(self.args)

    def configure_cpu_preprocess(self, descriptors):
        from slime.ray.mm_preprocess import CpuPreprocessDispatcher

        if self._cpu_preprocessor is not None:
            raise RuntimeError("CPU preprocessing was already configured")
        if len(descriptors) != self.train_parallel_config["dp_size"]:
            raise ValueError("CPU preprocessing DP descriptor count mismatch")
        snapshot_hook = None
        if getattr(self.args, "mm_preprocess_early_next_batch", False):
            snapshot_hook = getattr(importlib.import_module(self.generate_rollout.__module__), "snapshot_ready_pixel_batch", None)
            if snapshot_hook is None:
                raise ValueError("rollout plugin does not support read-only pixel snapshots")
        self._cpu_preprocessor = CpuPreprocessDispatcher(self.args, descriptors)
        if snapshot_hook is not None:
            from slime.utils.early_mm import NextPixelSlot
            identity_check = getattr(self.args, "mm_preprocess_identity_check", "digest")
            self._early_pixels = NextPixelSlot(
                lambda rid: self._snapshot_pixel_batch(snapshot_hook, rid, identity_check),
                self._prepare_pixel_batch, self._discard_pixel_batch, self.args.mm_preprocess_timeout,
                lambda event, rid: append_lightweight_debug({"record_type": "early_cpu_pixels", "event": event,
                    "rollout_id": rid, "component": "slime_rollout_manager"}),
                window=getattr(self.args, "mm_preprocess_early_window", None))
        append_lightweight_debug({
            "record_type": "cpu_preprocess_config", "component": "slime_rollout_manager",
            "run_id": self._cpu_preprocessor.run_id,
            "spec_digest": self._cpu_preprocessor.spec["digest"],
            "worker_count": len(self._cpu_preprocessor.workers),
            "bytes_per_node": self.args.mm_preprocess_max_bytes_per_node,
        })
        return {
            "run_id": self._cpu_preprocessor.run_id,
            "owned_actors": self._cpu_preprocessor.workers + self._cpu_preprocessor.ledgers,
        }

    def close_early_cpu_prepare(self):
        if self._early_pixels is not None:
            self._early_pixels.close()
            self._early_pixels = None

    def start_next_cpu_prepare(self, rollout_id):
        if self._early_pixels is None or rollout_id != self.rollout_id + 1 or rollout_id >= self.args.num_rollout:
            raise ValueError("invalid next-batch pixel preparation request")
        self._early_pixels.arm(rollout_id)
        return {"rollout_id": rollout_id, "status": "armed"}

    def _pixel_plan(self, data):
        return build_dp_schedule(self.args, self.train_parallel_config, [len(t) for t in data["tokens"]],
                                 global_batch_size=self.args.global_batch_size, rollout_indices=data["rollout_ids"])

    def _snapshot_pixel_batch(self, hook, rollout_id, identity_check):
        started = time.perf_counter()
        if identity_check == "exact":
            from slime.utils.early_mm import identity_check_mode
            # The plugin calls pixel_batch(samples); exact mode retains copies instead of hashing them.
            with identity_check_mode("exact"):
                batch = hook(self.args, rollout_id, self.data_source)
        else:
            batch = hook(self.args, rollout_id, self.data_source)
        if batch is not None:
            self._early_snapshot_ms = (rollout_id, (time.perf_counter() - started) * 1000.0)  # telemetry only
        return batch

    def _prepare_pixel_batch(self, rollout_id, batch):
        from slime.observability.phase_timing import PhaseTimer
        from slime.utils.early_mm import digest
        timer = PhaseTimer()
        exact = getattr(batch, "identity_check", "digest") == "exact"
        chunks = getattr(self.args, "mm_preprocess_chunks_per_rank", 1)
        with timer.activate():
            with timer.span("plan"):
                plan = self._pixel_plan(batch.data)
            with timer.span("plan_digest"):
                contract = {"nonce": uuid.uuid4().hex, "manifest": batch.manifest, "plan": digest(plan)}
            if exact:
                contract["identity_check"] = "exact"
            tickets, rank_tickets = [], []
            try:
                with timer.span("submit"):
                    for rank, partition in enumerate(plan[0]):
                        shard = {"partition": partition}
                        for key in ("tokens", "response_lengths", "multimodal_train_inputs"):
                            shard[key] = [batch.data[key][i] for i in partition]
                        if chunks > 1:
                            rank_tickets.append(self._submit_pixel_chunks(rollout_id, rank, shard, contract, chunks, tickets))
                        else:
                            tickets.append(self._cpu_preprocessor.submit_pixels(rollout_id, rank, shard, contract))
                result = {"contract": contract, "tickets": tickets}
            except Exception:
                self._discard_pixel_batch({"tickets": tickets})
                raise
        if chunks > 1:
            result["rank_tickets"] = rank_tickets
        if exact:
            # Retained for the exact commit check; popped there (bounded to this one batch).
            result["batch"] = batch
        self._emit_early_pixel_timing(rollout_id, timer, contract, chunks, len(tickets))
        return result

    def _submit_pixel_chunks(self, rollout_id, rank, shard, contract, chunks, tickets):
        from slime.utils.mm_preprocess import chunk_bounds, chunk_weights
        bounds = chunk_bounds(chunk_weights(shard), chunks)
        own = []
        for index, (start, end) in enumerate(bounds):
            chunk = {key: value[start:end] for key, value in shard.items()}
            chunk["_pixel_chunk"] = {"index": index, "count": len(bounds), "start": start, "end": end}
            ticket = self._cpu_preprocessor.submit_pixels(rollout_id, rank, chunk, contract)
            tickets.append(ticket)  # flat ownership list first: a later failure still drains it
            own.append(ticket)
        return own

    def _emit_early_pixel_timing(self, rollout_id, timer, contract, chunks, ticket_count):
        try:
            timing = timer.timing_ms()
            snapshot = getattr(self, "_early_snapshot_ms", None)
            if isinstance(snapshot, tuple) and snapshot[0] == rollout_id:
                timing["snapshot_build"] = snapshot[1]
            append_lightweight_debug({
                "record_type": "early_pixel_phase_timing", "component": "slime_rollout_manager",
                "rollout_id": rollout_id, "identity_check": contract.get("identity_check", "digest"),
                "chunks_per_rank": chunks, "tickets": ticket_count, "timing_ms": timing,
            })
        except Exception:
            logger.debug("early pixel phase telemetry failed", exc_info=True)

    def _discard_pixel_batch(self, batch):
        from slime.ray.mm_preprocess import discard_pixel_tickets
        discard_pixel_tickets(batch["tickets"], self.args.mm_preprocess_timeout)
        batch.pop("batch", None)  # exact mode: drop the retained snapshot once drained

    def close_cpu_preprocess(self):
        self.close_early_cpu_prepare()
        if self._cpu_preprocessor is not None:
            self._cpu_preprocessor.close()
            self._cpu_preprocessor = None

    @property
    def server(self) -> Any | None:
        """Default server (first model).  For backward compatibility."""
        if not self.servers:
            return None
        return next(iter(self.servers.values()))

    def _get_updatable_server(self) -> Any | None:
        """Return the server with ``update_weights=True``.

        When multiple updatable servers exist, returns the first one
        (multi-model weight update is not yet supported).
        """
        for srv in self.servers.values():
            if srv.update_weights:
                return srv
        return None

    @property
    def rollout_engines(self):
        """All node-0 engines across all servers / models."""
        return [e for srv in self.servers.values() for e in srv.engines]

    def get_updatable_engines_and_lock(self):
        """Return engines eligible for weight updates.

        Returns engines from the first model that has
        ``update_weights=True``.  Frozen models (reference, reward,
        etc.) are automatically excluded.
        """
        srv = self._get_updatable_server()
        engines = srv.engines if srv else []
        gpu_counts = srv.engine_gpu_counts if srv else []
        gpu_offsets = srv.engine_gpu_offsets if srv else []
        parallel_configs = srv.engine_parallel_configs if srv else []
        num_new = srv.num_new_engines if srv else 0
        return engines, self.rollout_engine_lock, num_new, gpu_counts, gpu_offsets, parallel_configs

    def prepare_policy_update(self, policy_version: int):
        """Run an optional rollout hook before serving weights are changed."""
        return self._call_policy_update_hook("prepare_policy_update", policy_version)

    def finish_policy_update(self, policy_version: int):
        """Run an optional rollout hook after serving weights changed successfully."""
        mixed_policy_episode = str(
            getattr(self.args, "polar_allow_mixed_policy_episode", False)
        ).strip().lower() in {"1", "true", "yes", "on"}
        # Publish the verified scheduler frontier while both admission and all
        # serving engines are still paused. Active episodes may resume only
        # after their new behavior version is causally valid to the worker.
        self._call_policy_update_hook("commit_policy_update", policy_version)
        if mixed_policy_episode:
            # Mixed-policy updaters leave engines paused until the driver has
            # verified every committed version. Resume while admission is
            # still closed, then publish the scheduler frontier via the hook.
            server = self._get_updatable_server()
            engines = server.engines if server else []
            ray.get([engine.continue_generation.remote() for engine in engines])
        return self._call_policy_update_hook("finish_policy_update", policy_version)

    def abort_policy_update(self, policy_version: int):
        """Run an optional rollout hook after a failed serving-weight update."""
        mixed_policy_episode = str(
            getattr(self.args, "polar_allow_mixed_policy_episode", False)
        ).strip().lower() in {"1", "true", "yes", "on"}
        if mixed_policy_episode:
            # update_weights_from_distributed is multi-chunk and has no
            # rollback. It may fail while engines are already paused, or the
            # later all-engine version check may fail after the updater has
            # resumed them. In both cases re-establish a generation barrier
            # before the bridge leaves admission fail-closed.
            server = self._get_updatable_server()
            engines = server.engines if server else []
            ray.get([engine.pause_generation.remote() for engine in engines])
        return self._call_policy_update_hook("abort_policy_update", policy_version)

    def _call_policy_update_hook(self, name: str, policy_version: int):
        hook = self.policy_update_hooks.get(name)
        if hook is None:
            return None
        logger.info("Calling rollout lifecycle hook %s(policy_version=%s)", name, policy_version)
        return hook(self.args, int(policy_version))

    def get_num_rollout_per_epoch(self):
        assert self.args.rollout_global_dataset
        return len(self.data_source) // self.args.rollout_batch_size

    def generate(self, rollout_id):
        if self._early_pixels is None:
            return self._generate(rollout_id)
        with self._generation_lock:
            from slime.observability.phase_timing import PhaseTimer
            timer = PhaseTimer()
            with timer.span("take_join"):
                pending = self._early_pixels.take(rollout_id)
            self._pixel_transaction = pending
            try:
                with timer.activate():
                    return self._generate(rollout_id)
            except BaseException:
                if isinstance(pending, dict):
                    try:
                        self._discard_pixel_batch(pending)
                    except Exception:
                        logger.exception("Could not drain unconsumed pixel preparation; run must stop")
                raise
            finally:
                self._pixel_transaction = None

    def _emit_handoff_timing(self, rollout_id, timer, sample_count, identity_check):
        try:
            path = "no_early" if self._early_pixels is None else ("early_taken" if identity_check else "early_miss")
            append_lightweight_debug({
                "record_type": "handoff_phase_timing", "component": "slime_rollout_manager",
                "rollout_id": rollout_id, "sample_count": sample_count, "path": path,
                "identity_check": identity_check,
                "chunks_per_rank": getattr(self.args, "mm_preprocess_chunks_per_rank", 1),
                "timing_ms": timer.timing_ms(),
            })
        except Exception:
            logger.debug("handoff phase telemetry failed", exc_info=True)

    def _generate(self, rollout_id):
        from slime.observability import phase_timing
        timer = phase_timing.active()
        if timer is None:
            # Direct call (no early-pixel slot): own a timer for this rollout's phase record.
            timer = phase_timing.PhaseTimer()
            with timer.activate():
                return self._generate(rollout_id)
        start_time = time.time()
        start_monotonic = time.perf_counter()
        self.rollout_id = rollout_id
        set_current_rollout_id(rollout_id)
        self.health_monitoring_resume()
        if self.args.ci_test and self.args.use_fault_tolerance and rollout_id >= 2:
            self._try_ci_fault_injection()
        with timer.span("get_rollout_data"):
            data, metrics = self._get_rollout_data(rollout_id=rollout_id)
        if isinstance(self._pixel_transaction, Exception):
            raise self._pixel_transaction  # deferred until current batch's original consumption boundary
        identity_check = None
        if self._pixel_transaction is not None:
            from slime.utils.early_mm import pixel_batch, verify_pixel_batch
            identity_check = self._pixel_transaction["contract"].get("identity_check", "digest")
            with timer.span("identity_check"):
                if identity_check == "exact":
                    # Strict equality with the retained snapshot (no hashing); fail closed if absent.
                    snapshot = self._pixel_transaction.pop("batch", None)
                    if snapshot is None or not verify_pixel_batch(data, snapshot):
                        raise ValueError("prepared pixels do not match accepted batch manifest")
                    del snapshot  # per-rank ticket snapshots are released as each rank binds
                elif pixel_batch(data).manifest != self._pixel_transaction["contract"]["manifest"]:
                    raise ValueError("prepared pixels do not match accepted batch manifest")
        sample_count = len(data)
        with timer.span("group_records"):
            for record in build_rollout_group_records(data, self.args, rollout_id):
                append_lightweight_debug(record)
        with timer.span("save_debug_rollout_data"):
            save_debug_rollout_data(
                self.args.save_debug_rollout_data,
                data,
                rollout_id=rollout_id,
                evaluation=False,
            )
        with timer.span("log_rollout_data"):
            log_rollout_data(rollout_id, self.args, data, metrics, time.time() - start_time)
        if self.args.debug_rollout_only:
            append_lightweight_debug(
                {
                    "record_type": "rollout_handoff",
                    "component": "slime_rollout_manager",
                    "rollout_id": rollout_id,
                    "sample_count": sample_count,
                    "debug_rollout_only": True,
                    "timing_ms": {
                        "rollout_generate_and_bridge": max(
                            0.0, time.perf_counter() - start_monotonic
                        )
                        * 1000.0,
                    },
                    "metrics": _lightweight_scalar_metrics(metrics),
                }
            )
            self._emit_handoff_timing(rollout_id, timer, sample_count, identity_check)
            # if debug rollout only, we don't convert samples to train data and directly return
            return
        convert_started = time.perf_counter()
        data = self._convert_samples_to_train_data(data)
        convert_finished = time.perf_counter()
        timer.add("sample_to_train", convert_finished - convert_started)
        split_started = time.perf_counter()
        refs = self._split_train_data_by_dp(data)
        split_finished = time.perf_counter()
        timer.add("schedule_tensorize_ray_put", split_finished - split_started)
        logger.info(
            "Slime rollout handoff timing rollout_id=%s generate_and_bridge_ms=%.3f "
            "sample_to_train_ms=%.3f schedule_tensorize_ray_put_ms=%.3f",
            rollout_id,
            max(0.0, convert_started - start_monotonic) * 1000.0,
            max(0.0, convert_finished - convert_started) * 1000.0,
            max(0.0, split_finished - split_started) * 1000.0,
        )
        append_lightweight_debug(
            {
                "record_type": "rollout_handoff",
                "component": "slime_rollout_manager",
                "rollout_id": rollout_id,
                "sample_count": sample_count,
                "debug_rollout_only": False,
                "timing_ms": {
                    "rollout_generate_and_bridge": max(
                        0.0, convert_started - start_monotonic
                    )
                    * 1000.0,
                    "sample_to_train": max(
                        0.0, convert_finished - convert_started
                    )
                    * 1000.0,
                    "schedule_tensorize_ray_put": max(
                        0.0, split_finished - split_started
                    )
                    * 1000.0,
                },
                "metrics": _lightweight_scalar_metrics(metrics),
            }
        )
        self._emit_handoff_timing(rollout_id, timer, sample_count, identity_check)
        return refs

    def eval(self, rollout_id):
        if self.args.debug_train_only:
            # if debug train only, we don't generate evaluation data
            return
        set_current_rollout_id(rollout_id)
        self.health_monitoring_resume()

        result = call_rollout_fn(self.eval_generate_rollout, self.args, rollout_id, self.data_source, evaluation=True)
        data = result.data
        save_debug_rollout_data(
            self.args.save_debug_rollout_data,
            data,
            rollout_id=rollout_id,
            evaluation=True,
        )
        log_eval_rollout_data(rollout_id, self.args, data, result.metrics)

    def save(self, rollout_id):
        self.data_source.save(rollout_id)

    def load(self, rollout_id=None):
        self.data_source.load(rollout_id)

    def offload(self):
        self.health_monitoring_pause()
        for srv in self.servers.values():
            srv.offload()

    def onload(self, tags: list[str] | None = None):
        for srv in self.servers.values():
            srv.onload(tags)

    def onload_weights(self):
        for srv in self.servers.values():
            srv.onload_weights()

    def onload_kv(self):
        for srv in self.servers.values():
            srv.onload_kv()

    def recover_updatable_engines(self):
        """Restart dead updatable rollout engines before the next weight update.

        Recovers the updatable model (the one that receives weight
        updates from training).
        """
        self.health_monitoring_pause()
        srv = self._get_updatable_server()
        if self.rollout_id == -1 or srv is None:
            return

        srv.recover()

    def clear_updatable_num_new_engines(self):
        # when fault tolerance is not enabled, we need to manually clear num_new_engines after update_weights
        srv = self._get_updatable_server()
        if srv:
            srv.num_new_engines = 0

    def health_monitoring_pause(self) -> None:
        for monitor in self._health_monitors:
            monitor.pause()

    def health_monitoring_resume(self) -> None:
        for monitor in self._health_monitors:
            monitor.resume()

    def check_weights(self, action: str):
        return ray.get([engine.check_weights.remote(action=action) for engine in self.rollout_engines])

    def get_updatable_engine_weight_versions(self) -> list[str]:
        """Read the committed version from every engine receiving actor weights."""

        server = self._get_updatable_server()
        engines = server.engines if server else []
        versions = ray.get([engine.get_weight_version.remote() for engine in engines])
        return [str(version) for version in versions]

    def _get_rollout_data(self, rollout_id):
        if self.args.load_debug_rollout_data:
            data = load_debug_rollout_data(
                self.args.load_debug_rollout_data,
                rollout_id=rollout_id,
                subsample_ratio=self.args.load_debug_rollout_data_subsample,
            )
            metrics = None
        else:
            data = call_rollout_fn(self.generate_rollout, self.args, rollout_id, self.data_source, evaluation=False)
            metrics = data.metrics
            data = data.samples
            # Enforce the rollout_id contract before flattening: any list[Sample]
            # encountered in the nested output must have rollout_id set on every
            # element. Default rollouts inherit it from the data source; compact /
            # subagent paths that split one rollout into N training samples must
            # set the same rollout_id on every sibling so the loss reducer counts
            # the rollout once instead of N times.
            validate_rollout_id_annotated(data)
            # flatten the data if it is a list of lists
            while isinstance(data[0], list):
                data = list(itertools.chain.from_iterable(data))

        return data, metrics

    def _post_process_rewards(self, samples: list[Sample] | list[list[Sample]]):
        if self.custom_reward_post_process_func is not None:
            return self.custom_reward_post_process_func(self.args, samples)

        raw_rewards = [sample.get_reward_value(self.args) for sample in samples]
        if (
            self.args.advantage_estimator in ["grpo", "gspo", "cispo", "reinforce_plus_plus_baseline"]
            and self.args.rewards_normalization
        ):
            # group norm
            rewards = torch.tensor(raw_rewards, dtype=torch.float)
            if rewards.shape[-1] == self.args.n_samples_per_prompt * self.args.rollout_batch_size:
                rewards = rewards.reshape(-1, self.args.n_samples_per_prompt)
            else:
                # when samples count are not equal in each group
                rewards = rewards.view(-1, rewards.shape[-1])
            mean = rewards.mean(dim=-1, keepdim=True)
            rewards = rewards - mean

            if self.args.advantage_estimator in ["grpo", "gspo", "cispo"] and self.args.grpo_std_normalization:
                std = rewards.std(dim=-1, keepdim=True)
                rewards = rewards / (std + 1e-6)

            return raw_rewards, rewards.flatten().tolist()

        return raw_rewards, raw_rewards

    def _convert_samples_to_train_data(self, samples: list[Sample] | list[list[Sample]]):
        """
        Convert inference generated samples to training data.
        """
        if self.custom_convert_samples_to_train_data_func is not None:
            return self.custom_convert_samples_to_train_data_func(self.args, samples)

        raw_rewards, rewards = self._post_process_rewards(samples)

        assert len(raw_rewards) == len(samples)
        assert len(rewards) == len(samples)

        rollout_ids = [sample.rollout_id for sample in samples]
        existed_rollout_id_values = set(rid for rid in rollout_ids if rid is not None)
        tmp_id = 0
        for i in range(len(rollout_ids)):
            if rollout_ids[i] is None:
                while tmp_id in existed_rollout_id_values:
                    tmp_id += 1
                rollout_ids[i] = tmp_id
                existed_rollout_id_values.add(tmp_id)

        train_data = {
            "tokens": [sample.tokens for sample in samples],
            "response_lengths": [sample.response_length for sample in samples],
            # some reward model, e.g. remote rm, may return multiple rewards,
            # we could use key to select the reward.
            "rewards": rewards,
            "raw_reward": raw_rewards,
            "truncated": [1 if sample.status == Sample.Status.TRUNCATED else 0 for sample in samples],
            "sample_indices": [sample.index for sample in samples],
            "rollout_ids": rollout_ids,
        }

        # loss mask
        # TODO: compress the loss mask
        loss_masks = []
        for sample in samples:
            # always instantiate loss_mask if not provided
            if sample.loss_mask is None:
                sample.loss_mask = [1] * sample.response_length

            assert (
                len(sample.loss_mask) == sample.response_length
            ), f"loss mask length {len(sample.loss_mask)} != response length {sample.response_length}"
            if sample.remove_sample:
                sample.loss_mask = [0] * sample.response_length
            loss_masks.append(sample.loss_mask)
        train_data["loss_masks"] = loss_masks

        # Per-rollout aggregate, precomputed at the step level (where we can
        # see every sample of every rollout) and broadcast per-sample so the
        # per-mb loss reducer uses the correct whole-rollout denominator even
        # when a rollout's samples land in different micro-batches (first-fit
        # packing can split a rollout across mbs):
        #
        #   ``rollout_mask_sums[i]`` — sum of loss-mask totals over every
        #   sample in sample i's rollout. Used as the reducer's denominator
        #   so summing partial contributions across mbs yields one
        #   token-weighted mean per rollout.
        rollout_id_list = train_data["rollout_ids"]
        mask_sums_per_sample = [sum(m) for m in loss_masks]
        rollout_total_mask: dict[int, int] = {}
        for rid, ms in zip(rollout_id_list, mask_sums_per_sample, strict=True):
            rollout_total_mask[rid] = rollout_total_mask.get(rid, 0) + ms
        train_data["rollout_mask_sums"] = [rollout_total_mask[rid] for rid in rollout_id_list]

        # Overwrite raw_reward when available. Mixed-source batches may only
        # populate this field for a subset of samples (e.g. SWE but not code).
        if any(sample.metadata and "raw_reward" in sample.metadata for sample in samples):
            train_data["raw_reward"] = [
                sample.metadata["raw_reward"] if sample.metadata and "raw_reward" in sample.metadata else sample.reward
                for sample in samples
            ]

        # For rollout buffer
        if samples[0].metadata and "round_number" in samples[0].metadata:
            train_data["round_number"] = [sample.metadata["round_number"] for sample in samples]

        # Add rollout log probabilities for off-policy correction
        if samples[0].rollout_log_probs is not None:
            train_data["rollout_log_probs"] = [sample.rollout_log_probs for sample in samples]

        if getattr(self.args, "rollout_top_p", 1.0) != 1.0:
            for sample in samples:
                assert sample.rollout_top_p_token_ids is not None
                assert sample.rollout_top_p_token_offsets is not None
                assert len(sample.rollout_top_p_token_offsets) == sample.response_length + 1, (
                    f"top-p token offsets length {len(sample.rollout_top_p_token_offsets)} "
                    f"!= response length + 1 {sample.response_length + 1}"
                )
                offset_end = int(sample.rollout_top_p_token_offsets[-1])
                assert offset_end == len(sample.rollout_top_p_token_ids), (
                    f"top-p token offsets[-1] {offset_end} "
                    f"!= token ids length {len(sample.rollout_top_p_token_ids)}"
                )
            train_data["rollout_top_p_token_ids"] = [sample.rollout_top_p_token_ids for sample in samples]
            train_data["rollout_top_p_token_offsets"] = [sample.rollout_top_p_token_offsets for sample in samples]

        if samples[0].rollout_routed_experts is not None:
            routed_experts = [torch.as_tensor(sample.rollout_routed_experts) for sample in samples]
            if getattr(self.args, "use_rollout_routing_replay", False):
                validate_rollout_routed_experts_for_replay(routed_experts, self.args)
            train_data["rollout_routed_experts"] = routed_experts

        if samples[0].train_metadata is not None:
            train_data["metadata"] = [sample.train_metadata for sample in samples]

        if any(sample.multimodal_train_inputs is not None for sample in samples):
            train_data["multimodal_train_inputs"] = [sample.multimodal_train_inputs for sample in samples]

        if samples[0].teacher_log_probs is not None:
            train_data["teacher_log_probs"] = [sample.teacher_log_probs for sample in samples]

        if samples[0].metadata is not None:
            train_data["source_names"] = [get_source(sample) for sample in samples]

        return train_data

    def set_train_parallel_config(self, config: dict):
        self.train_parallel_config = config

    def _split_train_data_by_dp(self, data):
        """Compute the DP/mbs schedule and package each rank's rollout_data
        into a Ray Box. The schedule itself is computed by
        :func:`build_dp_schedule` so it stays unit-testable without Ray/sglang.

        Step split is by rollout id (``samples[i].rollout_id``, falling back
        to ``samples[i].index``); each step holds exactly
        ``args.global_batch_size`` rollouts so the training-step count per
        rollout is fixed at ``rollout_batch_size * n_samples_per_prompt //
        global_batch_size`` regardless of how many training samples each
        rollout produced.
        """
        from slime.observability.phase_timing import add as phase_add, span as phase_span

        dp_size = self.train_parallel_config["dp_size"]
        total_lengths = [len(t) for t in data["tokens"]]
        data["total_lengths"] = total_lengths

        with phase_span("build_dp_schedule"):
            partitions, micro_batch_indices, num_microbatches, global_batch_sizes = build_dp_schedule(
                self.args,
                self.train_parallel_config,
                total_lengths,
                global_batch_size=self.args.global_batch_size,
                rollout_indices=data["rollout_ids"],
            )

        if self._pixel_transaction is not None:
            from slime.utils.early_mm import digest
            with phase_span("plan_check"):
                plan = (partitions, micro_batch_indices, num_microbatches, global_batch_sizes)
                if digest(plan) != self._pixel_transaction["contract"]["plan"]:
                    raise ValueError("prepared pixel DP plan differs from committed plan")

        chunks_per_rank = getattr(self.args, "mm_preprocess_chunks_per_rank", 1)
        # Package per-rank rollout_data
        rollout_data_refs = []
        for r in range(dp_size):
            slice_started = time.perf_counter()
            partition = partitions[r]
            rollout_data = {"partition": partition}
            for key in [
                "tokens",
                "multimodal_train_inputs",
                "response_lengths",
                "rewards",
                "truncated",
                "loss_masks",
                "round_number",
                "sample_indices",
                "rollout_ids",
                "rollout_mask_sums",
                "rollout_log_probs",
                "rollout_top_p_token_ids",
                "rollout_top_p_token_offsets",
                "rollout_routed_experts",
                "source_names",
                "prompt",
                "teacher_log_probs",
            ]:
                if key not in data:
                    continue
                rollout_data[key] = [data[key][j] for j in partition]
            # keys that need to be splited at train side
            for key in ["raw_reward", "total_lengths"]:
                if key not in data:
                    continue
                rollout_data[key] = data[key]
            rollout_data["global_batch_sizes"] = global_batch_sizes
            rollout_data["num_microbatches"] = num_microbatches
            rollout_data["micro_batch_indices"] = micro_batch_indices[r]
            phase_add("rank_slice", time.perf_counter() - slice_started)
            with phase_span("tensorize"):
                tensorize_rollout_data_for_training(rollout_data)
            transport = getattr(self.args, "rollout_data_transport", "object-store")
            if transport == "nixl":
                with phase_span("ray_put"):
                    rollout_data_refs.append(Box(ray.put(rollout_data, _tensor_transport="nixl")))
            elif transport == "object-store":
                if self._pixel_transaction is not None:
                    from slime.ray.mm_preprocess import bind_pixel_chunks, bind_pixels
                    with phase_span("bind_pixels"):
                        if "rank_tickets" in self._pixel_transaction:
                            rollout_data_refs.append(
                                bind_pixel_chunks(self._pixel_transaction["rank_tickets"][r], rollout_data))
                        else:
                            rollout_data_refs.append(bind_pixels(self._pixel_transaction["tickets"][r], rollout_data))
                    continue
                if chunks_per_rank > 1:
                    from slime.utils.mm_preprocess import enabled as mm_prefetch_enabled

                    if mm_prefetch_enabled(self.args):
                        if self._cpu_preprocessor is None:
                            raise RuntimeError("CPU preprocessing is not configured or has been closed")
                        # One worker task/lease per contiguous chunk; no whole-rank put.
                        with phase_span("cpu_submit"):
                            rollout_data_refs.append(
                                self._cpu_preprocessor.submit_chunks(self.rollout_id, r, rollout_data, chunks_per_rank))
                        continue
                with phase_span("ray_put"):
                    raw_ref = ray.put(rollout_data)
                from slime.utils.mm_preprocess import enabled

                if enabled(self.args):
                    if self._cpu_preprocessor is None:
                        raise RuntimeError("CPU preprocessing is not configured or has been closed")
                    with phase_span("cpu_submit"):
                        rollout_data_refs.append(self._cpu_preprocessor.submit(self.rollout_id, r, rollout_data, raw_ref))
                else:
                    rollout_data_refs.append(Box(raw_ref))
            else:
                raise ValueError(f"Unsupported rollout data transport: {transport!r}")
        return rollout_data_refs

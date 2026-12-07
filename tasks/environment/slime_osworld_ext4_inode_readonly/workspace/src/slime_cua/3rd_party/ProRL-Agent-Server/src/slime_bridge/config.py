"""Configuration helpers for Slime-driven Polar rollouts."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import os
import re
import math
from urllib.parse import urlsplit
from types import SimpleNamespace
from typing import Any

from polar.config import TopologyConfig
from slime_bridge.priority_gate import TERMINAL_FETCH_ORDER_ENV, TERMINAL_FETCH_ORDERS
from slime_bridge.outcome import DISABLED, POLICY, OUTCOME_POLICIES, validate_policy, validate_learning_options, format_failure_training_scope, resolve_budget_stop_reward

_PLACEHOLDER_RE = re.compile(r"{([^{}]+)}")


@dataclass(frozen=True, slots=True)
class PolarSlimeConfig:
    rollout_server_url: str
    task_template: dict[str, Any]
    task_id_template: str
    instruction_template: str | None
    reward_key: str
    max_concurrency: int
    max_session_concurrency: int
    max_async_level: int
    # Optional hard budget for the number of rollout batches admitted under
    # one serving-policy snapshot.  This is separate from max_async_level:
    # max_async_level bounds memory/concurrency, while this budget prevents a
    # rolling async window from sampling beyond the next weight-sync boundary.
    rollouts_per_policy: int | None
    # Optional ordered rolling lookahead. Unlike ``rollouts_per_policy``, this
    # does not pin a complete macro to one serving snapshot. In mixed-policy
    # mode the initial policy may admit this many ordered Frontier batches and
    # every subsequently committed policy opens exactly one successor batch.
    # Checkpoints may therefore contain speculative sampler progress and use
    # the explicitly non-exact recovery path in ``data_source.py``.
    rollout_admission_window: int | None
    allow_mixed_policy_episode: bool
    max_off_policy_steps: int
    request_timeout: float | None
    callback_host: str
    callback_enabled: bool
    poll_interval: float
    scoring_mode: str
    min_complete_accept_fraction: float
    max_consecutive_dropped_groups: int
    max_terminal_fetch_concurrency: int
    max_terminal_conversion_concurrency: int
    tokenizer_name_or_path: str | None
    add_generation_prompt: bool
    eval_dataset_name: str
    # Preserve an all-error task's zero-gradient outcomes instead of retrying
    # the same ordered Frontier slot indefinitely. Explicit opt-in only.
    accept_all_error_groups: bool = False
    model_failure_policy: str = DISABLED
    model_failure_penalty: float = -0.2
    format_failure_train_entire_trajectory: bool = False
    budget_stop_reward: float = 0.5
    budget_terminal_advantage_mode: str = "two_group_baselines"
    outcome_success_threshold: float = 0.8
    format_stop_threshold: float | None = None
    episode_format_warn_threshold: float | None = None
    episode_format_stop_threshold: float | None = None
    episode_format_stop_consecutive_batches: int = 1
    result_transport: str = "legacy"
    bulk_result_url: str | None = None
    episode_max_bytes: int = 256 * 1024**2
    episode_max_wire_bytes: int = 256 * 1024**2
    episode_fetch_retries: int = 2
    # Order in which contended terminal fetch/conversion slots are granted:
    # "fifo" (historical) or "oldest_batch_first" (smallest target rollout id
    # first, then arrival). Never changes what is fetched or produced.
    terminal_fetch_order: str = "fifo"


def resolve_polar_slime_config(args: Any) -> PolarSlimeConfig:
    rollout_server_url = getattr(args, "polar_rollout_url", None)
    topology_path = getattr(args, "polar_topology_path", None)
    if rollout_server_url is None and topology_path:
        rollout_server_url = TopologyConfig.load(topology_path).rollout.public_url
    if rollout_server_url is None:
        raise ValueError(
            "Polar rollout URL is not configured. Set polar_rollout_url or polar_topology_path "
            "in Slime's custom config YAML."
        )

    task_template = deepcopy(getattr(args, "polar_task_template", None) or {})
    if not isinstance(task_template, dict):
        raise ValueError("polar_task_template must be a mapping")
    if "agent" not in task_template:
        raise ValueError("polar_task_template must include an agent spec")

    max_async_level = int(getattr(args, "polar_max_async_level", 2))
    if max_async_level <= 0:
        raise ValueError("polar_max_async_level must be greater than 0")

    rollout_batch_size = int(getattr(args, "rollout_batch_size", 1) or 1)
    if rollout_batch_size <= 0:
        raise ValueError("rollout_batch_size must be greater than 0")

    group_size = int(getattr(args, "n_samples_per_prompt", 1) or 1)
    if group_size <= 0:
        raise ValueError("n_samples_per_prompt must be greater than 0")

    update_weights_interval = int(getattr(args, "update_weights_interval", 1) or 1)
    if update_weights_interval <= 0:
        raise ValueError("update_weights_interval must be greater than 0")

    max_concurrency = rollout_batch_size * max_async_level
    max_session_concurrency = max_concurrency * group_size
    rollouts_per_policy_value = getattr(args, "polar_rollouts_per_policy", None)
    rollouts_per_policy = (
        None
        if rollouts_per_policy_value in (None, "")
        else int(rollouts_per_policy_value)
    )
    if rollouts_per_policy is not None and rollouts_per_policy <= 0:
        raise ValueError("polar_rollouts_per_policy must be greater than 0")
    rollout_admission_window_value = getattr(
        args, "polar_rollout_admission_window", None
    )
    rollout_admission_window = (
        rollouts_per_policy
        if rollout_admission_window_value in (None, "")
        else int(rollout_admission_window_value)
    )
    if rollout_admission_window is not None and rollout_admission_window <= 0:
        raise ValueError("polar_rollout_admission_window must be greater than 0")
    allow_mixed_policy_episode = _as_bool(
        getattr(args, "polar_allow_mixed_policy_episode", False),
        name="polar_allow_mixed_policy_episode",
    )
    max_off_policy_steps = int(
        getattr(
            args,
            "polar_max_off_policy_steps",
            max_async_level + update_weights_interval,
        )
    )
    if max_off_policy_steps < 0:
        raise ValueError("polar_max_off_policy_steps must be non-negative")

    request_timeout = getattr(args, "polar_request_timeout", None)
    if request_timeout is not None:
        request_timeout = float(request_timeout)
        if request_timeout <= 0:
            raise ValueError("polar_request_timeout must be greater than 0")

    callback_enabled = _as_bool(
        getattr(args, "polar_callback_enabled", True),
        name="polar_callback_enabled",
    )
    callback_host = str(getattr(args, "polar_callback_host", "127.0.0.1")).strip()
    if not callback_host:
        raise ValueError("polar_callback_host must be a non-empty host or IP")
    if callback_host in {"0.0.0.0", "::"}:
        raise ValueError("polar_callback_host must be reachable by the rollout server, not a wildcard bind address")

    poll_interval = float(getattr(args, "polar_poll_interval", 2.0))
    if poll_interval <= 0:
        raise ValueError("polar_poll_interval must be greater than 0")

    scoring_mode = str(getattr(args, "polar_scoring_mode", "group")).strip().lower()
    if scoring_mode not in {"group", "individual"}:
        raise ValueError("polar_scoring_mode must be 'group' or 'individual'")

    min_complete_accept_fraction = float(
        getattr(args, "polar_min_complete_accept_fraction", 0.0) or 0.0
    )
    if not 0.0 <= min_complete_accept_fraction <= 1.0:
        raise ValueError("polar_min_complete_accept_fraction must be between 0 and 1")

    accept_all_error_groups = _as_bool(
        getattr(args, "polar_accept_all_error_groups", False),
        name="polar_accept_all_error_groups",
    )
    if accept_all_error_groups and not _as_bool(
        getattr(args, "frontier_exclude_session_errors", False),
        name="frontier_exclude_session_errors",
    ):
        raise ValueError(
            "polar_accept_all_error_groups requires frontier_exclude_session_errors"
        )

    model_failure_policy = str(getattr(args, "polar_model_failure_policy", DISABLED))
    model_failure_penalty = float(getattr(args, "polar_model_failure_penalty", -0.2))
    validate_policy(model_failure_policy, model_failure_penalty)
    validate_learning_options(args)
    full_format = format_failure_training_scope(model_failure_policy,
        getattr(args, "polar_format_failure_train_entire_trajectory", False)) == "whole_trajectory"
    format_stop_threshold = getattr(args, "polar_format_stop_threshold", None)
    if format_stop_threshold is not None:
        format_stop_threshold = float(format_stop_threshold)
        if not 0 <= format_stop_threshold <= 1 or model_failure_policy not in OUTCOME_POLICIES:
            raise ValueError("format stop threshold requires format_terminal_v1 and finite threshold in [0, 1]")
    episode_thresholds = {}
    for name in ("episode_format_warn_threshold", "episode_format_stop_threshold"):
        value = getattr(args, "polar_" + name, None)
        if value is not None:
            if isinstance(value, bool):
                raise ValueError("episode format threshold cannot be boolean")
            value = float(value)
            if not math.isfinite(value) or not 0 <= value <= 1 or model_failure_policy not in OUTCOME_POLICIES:
                raise ValueError("episode format threshold requires a versioned outcome policy and finite [0,1] value")
        episode_thresholds[name] = value
    warn, stop = episode_thresholds.values()
    if warn is not None and stop is not None and warn > stop:
        raise ValueError("episode format warning threshold exceeds stop threshold")
    consecutive = getattr(args, "polar_episode_format_stop_consecutive_batches", 1)
    if type(consecutive) is not int or consecutive < 1:
        raise ValueError("polar_episode_format_stop_consecutive_batches must be a positive integer")
    if consecutive > 1 and stop is None:
        raise ValueError("consecutive episode format stop requires a stop threshold")
    episode_thresholds["episode_format_stop_consecutive_batches"] = consecutive
    if model_failure_policy in OUTCOME_POLICIES:
        if not _as_bool(getattr(args, "frontier_exclude_session_errors", False), name="frontier_exclude_session_errors"):
            raise ValueError("format_terminal_v1 requires exclusion of unknown/system outcomes")
        if min_complete_accept_fraction != 0:
            raise ValueError("format_terminal_v1 requires polar_min_complete_accept_fraction=0; model failures are trainable")
        if str(getattr(args, "polar_reward_key", None) or getattr(args, "reward_key", "score")) in {"task_reward", "training_reward"}:
            raise ValueError("task_reward/training_reward are reserved outcome fields; keep legacy reward_key=score")
        threshold = float(getattr(args, "frontier_success_threshold", 0.8))
        if not 0 <= threshold <= 1:
            raise ValueError("frontier_success_threshold must be finite in [0, 1]")

    max_consecutive_dropped_groups = int(
        getattr(args, "polar_max_consecutive_dropped_groups", 32)
    )
    if max_consecutive_dropped_groups <= 0:
        raise ValueError("polar_max_consecutive_dropped_groups must be greater than 0")
    max_terminal_fetch_concurrency = int(
        getattr(args, "polar_max_terminal_fetch_concurrency", 1)
    )
    if max_terminal_fetch_concurrency <= 0:
        raise ValueError("polar_max_terminal_fetch_concurrency must be greater than 0")
    max_terminal_conversion_concurrency = int(
        getattr(args, "polar_max_terminal_conversion_concurrency", 1)
    )
    if max_terminal_conversion_concurrency <= 0:
        raise ValueError(
            "polar_max_terminal_conversion_concurrency must be greater than 0"
        )

    terminal_fetch_order = getattr(args, "polar_terminal_fetch_order", None)
    if terminal_fetch_order in (None, ""):
        terminal_fetch_order = os.environ.get(TERMINAL_FETCH_ORDER_ENV, "").strip() or "fifo"
    terminal_fetch_order = str(terminal_fetch_order).strip().lower()
    if terminal_fetch_order not in TERMINAL_FETCH_ORDERS:
        raise ValueError(
            f"polar_terminal_fetch_order/{TERMINAL_FETCH_ORDER_ENV} must be one of "
            f"{TERMINAL_FETCH_ORDERS}"
        )

    result_transport = str(getattr(args, "polar_result_transport", "legacy"))
    if result_transport not in {"legacy", "episode-v2"}:
        raise ValueError("polar_result_transport must be legacy or episode-v2")
    bulk_result_url = getattr(args, "polar_bulk_result_url", None)
    if result_transport == "episode-v2":
        if callback_enabled:
            raise ValueError("episode-v2 requires polar_callback_enabled=false")
        parsed = urlsplit(str(bulk_result_url or ""))
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError("episode-v2 requires an explicit safe polar_bulk_result_url")
        bulk_result_url = str(bulk_result_url).rstrip("/")
        if bulk_result_url == str(rollout_server_url).rstrip("/"):
            raise ValueError("bulk result endpoint must be isolated from control endpoint")
        if request_timeout is not None and not math.isfinite(request_timeout):
            raise ValueError("episode-v2 timeout must be finite")
        if not math.isfinite(poll_interval):
            raise ValueError("episode-v2 poll interval must be finite")
    episode_max_bytes = int(getattr(args, "polar_episode_max_bytes", 256 * 1024**2))
    episode_max_wire_bytes = int(getattr(args, "polar_episode_max_wire_bytes", 256 * 1024**2))
    episode_fetch_retries = int(getattr(args, "polar_episode_fetch_retries", 2))
    if min(episode_max_bytes, episode_max_wire_bytes) <= 0 or not 0 <= episode_fetch_retries <= 10:
        raise ValueError("episode byte limits must be positive and fetch retries in [0,10]")

    return PolarSlimeConfig(
        rollout_server_url=str(rollout_server_url).rstrip("/"),
        task_template=task_template,
        task_id_template=str(
            getattr(args, "polar_task_id_template", "polar-slime-{rollout_id}-{sample.group_index}")
        ),
        instruction_template=getattr(args, "polar_instruction_template", None),
        reward_key=str(
            getattr(args, "polar_reward_key", None)
            or getattr(args, "reward_key", None)
            or "score"
        ),
        max_concurrency=max_concurrency,
        max_session_concurrency=max_session_concurrency,
        max_async_level=max_async_level,
        rollouts_per_policy=rollouts_per_policy,
        rollout_admission_window=rollout_admission_window,
        allow_mixed_policy_episode=allow_mixed_policy_episode,
        max_off_policy_steps=max_off_policy_steps,
        request_timeout=request_timeout,
        callback_host=callback_host,
        callback_enabled=callback_enabled,
        poll_interval=poll_interval,
        scoring_mode=scoring_mode,
        min_complete_accept_fraction=min_complete_accept_fraction,
        max_consecutive_dropped_groups=max_consecutive_dropped_groups,
        max_terminal_fetch_concurrency=max_terminal_fetch_concurrency,
        max_terminal_conversion_concurrency=max_terminal_conversion_concurrency,
        tokenizer_name_or_path=getattr(args, "hf_checkpoint", None),
        add_generation_prompt=bool(getattr(args, "polar_add_generation_prompt", True)),
        eval_dataset_name=str(getattr(args, "polar_eval_dataset_name", "polar_eval")),
        accept_all_error_groups=accept_all_error_groups,
        model_failure_policy=model_failure_policy,
        model_failure_penalty=model_failure_penalty,
        format_failure_train_entire_trajectory=full_format,
        budget_stop_reward=resolve_budget_stop_reward(model_failure_policy, getattr(args, "polar_budget_stop_reward", 0.5)),
        budget_terminal_advantage_mode=getattr(args, "polar_budget_terminal_advantage_mode", "two_group_baselines"),
        outcome_success_threshold=float(getattr(args, "frontier_success_threshold", 0.8)),
        format_stop_threshold=format_stop_threshold,
        **episode_thresholds,
        result_transport=result_transport,
        bulk_result_url=bulk_result_url,
        episode_max_bytes=episode_max_bytes,
        episode_max_wire_bytes=episode_max_wire_bytes,
        episode_fetch_retries=episode_fetch_retries,
        terminal_fetch_order=terminal_fetch_order,
    )


def _as_bool(value: Any, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def resolve_sglang_router_base_url(args: Any) -> str | None:
    ip = getattr(args, "sglang_router_ip", None)
    port = getattr(args, "sglang_router_port", None)
    if ip in (None, "") or port in (None, ""):
        return None
    return f"http://{ip}:{port}"


def render_task_payload(
    *,
    args: Any,
    config: PolarSlimeConfig,
    sample: Any,
    instruction: str,
    rollout_id: int,
    task_position: int,
    num_rollouts: int,
) -> dict[str, Any]:
    context = _build_context(
        args=args,
        sample=sample,
        instruction=instruction,
        rollout_id=rollout_id,
        task_position=task_position,
        num_rollouts=num_rollouts,
    )
    payload = _render_template_value(deepcopy(config.task_template), context)
    if not isinstance(payload, dict):
        raise ValueError("polar_task_template must render to a mapping")

    payload["task_id"] = str(_render_template_value(config.task_id_template, context))
    payload["instruction"] = instruction
    payload["num_samples"] = num_rollouts
    return payload


def render_instruction(
    *,
    args: Any,
    config: PolarSlimeConfig,
    sample: Any,
    prompt_text: str,
    rollout_id: int,
    task_position: int,
    num_rollouts: int,
) -> str:
    template = config.instruction_template
    if not template:
        return prompt_text
    context = _build_context(
        args=args,
        sample=sample,
        instruction=prompt_text,
        rollout_id=rollout_id,
        task_position=task_position,
        num_rollouts=num_rollouts,
    )
    rendered = _render_template_value(template, context)
    if not isinstance(rendered, str):
        raise ValueError("polar_instruction_template must render to a string")
    return rendered


def render_topology_template(topology_path: str | Path, args: Any) -> dict[str, Any]:
    """Load a topology template and point every gateway node at Slime's router."""
    router_url = resolve_sglang_router_base_url(args)
    if router_url is None:
        raise ValueError("sglang_router_ip and sglang_router_port must be set to render topology")

    topology = TopologyConfig.load(topology_path)
    return {
        "rollout": {
            "host": topology.rollout.host,
            "port": topology.rollout.port,
            "public_url": topology.rollout.public_url,
            "save_dir": topology.rollout.save_dir,
            "dispatch_poll_interval_seconds": topology.rollout.dispatch_poll_interval_seconds,
            "callback_grace_seconds": topology.rollout.callback_grace_seconds,
        },
        "gateway": {
            "heartbeat_interval_seconds": topology.gateway.heartbeat_interval_seconds,
            "rollout_server_url": topology.gateway.rollout_server_url,
            "nodes": [
                {
                    "id": node.id,
                    "host": node.host,
                    "port": node.port,
                    "public_url": node.public_url,
                    "model_served": node.model_served,
                    "inference": {
                        "engine": "sglang",
                        "base_url": router_url,
                    },
                    "max_init_workers": node.max_init_workers,
                    "max_run_workers": node.max_run_workers,
                    "ready_buffer_target": node.ready_buffer_target,
                    "max_postrun_workers": node.max_postrun_workers,
                    **(
                        {"default_runtime": node.default_runtime.model_dump(mode="python")}
                        if node.default_runtime is not None
                        else {}
                    ),
                }
                for node in topology.gateway.nodes
            ],
        },
    }


def _build_context(
    *,
    args: Any,
    sample: Any,
    instruction: str,
    rollout_id: int,
    task_position: int,
    num_rollouts: int,
) -> dict[str, Any]:
    args_namespace = SimpleNamespace(**vars(args)) if hasattr(args, "__dict__") else args
    metadata = deepcopy(getattr(sample, "metadata", None) or {})
    return {
        "args": args_namespace,
        "instruction": instruction,
        "num_rollouts": num_rollouts,
        "rollout_id": rollout_id,
        "sglang": SimpleNamespace(router_base_url=resolve_sglang_router_base_url(args)),
        "sample": SimpleNamespace(
            prompt=deepcopy(getattr(sample, "prompt", "")),
            response=deepcopy(getattr(sample, "response", "")),
            label=getattr(sample, "label", None),
            metadata=_to_namespace(metadata),
            index=getattr(sample, "index", None),
            group_index=getattr(sample, "group_index", None),
            status=getattr(sample, "status", None),
        ),
        "task_position": task_position,
    }


def _render_template_value(value: Any, context: dict[str, Any]) -> Any:
    if isinstance(value, str):
        if match := re.fullmatch(r"{([^{}]+)}", value):
            resolved = deepcopy(_resolve_path(context, match.group(1)))
            return _from_namespace(resolved)

        def replace(match: re.Match[str]) -> str:
            resolved = _resolve_path(context, match.group(1))
            return "" if resolved is None else str(resolved)

        return _PLACEHOLDER_RE.sub(replace, value)

    if isinstance(value, list):
        return [_render_template_value(item, context) for item in value]

    if isinstance(value, dict):
        return {
            str(key): _render_template_value(item, context)
            for key, item in value.items()
        }

    return value


def _resolve_path(context: dict[str, Any], path: str) -> Any:
    current: Any = context
    for part in path.split("."):
        if isinstance(current, dict):
            if part not in current:
                raise ValueError(f"Unknown template variable: {path}")
            current = current[part]
            continue

        if hasattr(current, part):
            current = getattr(current, part)
            continue

        raise ValueError(f"Unknown template variable: {path}")
    return current


def _to_namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _to_namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_to_namespace(item) for item in value]
    return value


def _from_namespace(value: Any) -> Any:
    """Convert SimpleNamespace trees back to plain dicts for JSON serialization."""
    if isinstance(value, SimpleNamespace):
        return {k: _from_namespace(v) for k, v in vars(value).items()}
    if isinstance(value, dict):
        return {k: _from_namespace(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_from_namespace(item) for item in value]
    return value

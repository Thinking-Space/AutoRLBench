from __future__ import annotations

from types import SimpleNamespace

import pytest

from slime_bridge.config import (
    render_instruction,
    render_task_payload,
    render_topology_template,
    resolve_polar_slime_config,
    resolve_sglang_router_base_url,
)


def _args(**overrides):
    base = {
        "polar_rollout_url": "http://rollout:8080/",
        "polar_task_template": {
            "agent": {"harness": "codex", "model_name": "{args.model_name}"},
            "runtime": {"image": "{sample.metadata.image}"},
            "metadata": {"instance": "{sample.metadata.instance_id}"},
        },
        "polar_task_id_template": "task-{rollout_id}-{sample.group_index}",
        "polar_instruction_template": "Instruction: {instruction}",
        "polar_reward_key": "score",
        "polar_max_async_level": 2,
        "polar_rollouts_per_policy": None,
        "rollout_batch_size": 3,
        "n_samples_per_prompt": 4,
        "update_weights_interval": 5,
        "polar_request_timeout": 60,
        "polar_callback_host": "127.0.0.1",
        "polar_callback_enabled": False,
        "polar_poll_interval": 2.5,
        "polar_scoring_mode": "group",
        "polar_min_complete_accept_fraction": 0.0,
        "hf_checkpoint": "tokenizer-name",
        "polar_add_generation_prompt": True,
        "polar_eval_dataset_name": "eval",
        "model_name": "openai/gpt-test",
        "sglang_router_ip": "127.0.0.1",
        "sglang_router_port": 30000,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_resolve_polar_slime_config_computes_concurrency_and_normalizes_url() -> None:
    config = resolve_polar_slime_config(_args())

    assert config.rollout_server_url == "http://rollout:8080"
    assert config.max_concurrency == 6
    assert config.max_session_concurrency == 24
    assert config.max_off_policy_steps == 7
    assert config.rollouts_per_policy is None
    assert config.rollout_admission_window is None
    assert config.allow_mixed_policy_episode is False
    assert config.request_timeout == 60.0
    assert config.callback_enabled is False
    assert config.poll_interval == 2.5
    assert config.min_complete_accept_fraction == 0.0
    assert config.max_consecutive_dropped_groups == 32
    assert config.max_terminal_fetch_concurrency == 1
    assert config.max_terminal_conversion_concurrency == 1
    assert config.accept_all_error_groups is False


def test_all_error_group_admission_requires_completed_only_outcomes() -> None:
    with pytest.raises(ValueError, match="requires frontier_exclude_session_errors"):
        resolve_polar_slime_config(_args(polar_accept_all_error_groups=True))
    config = resolve_polar_slime_config(_args(
        polar_accept_all_error_groups="true",
        frontier_exclude_session_errors="true",
    ))
    assert config.accept_all_error_groups is True
    assert resolve_polar_slime_config(_args(polar_accept_all_error_groups="false")).accept_all_error_groups is False


def test_resolve_macro_policy_and_terminal_concurrency() -> None:
    config = resolve_polar_slime_config(
        _args(
            polar_rollouts_per_policy=5,
            polar_max_terminal_fetch_concurrency=8,
            polar_max_terminal_conversion_concurrency=8,
        )
    )

    assert config.rollouts_per_policy == 5
    assert config.rollout_admission_window == 5
    assert config.max_terminal_fetch_concurrency == 8
    assert config.max_terminal_conversion_concurrency == 8


def test_resolve_independent_mixed_policy_admission_window() -> None:
    config = resolve_polar_slime_config(
        _args(
            polar_rollouts_per_policy=None,
            polar_rollout_admission_window=5,
            polar_allow_mixed_policy_episode=True,
        )
    )

    assert config.rollouts_per_policy is None
    assert config.rollout_admission_window == 5
    assert config.allow_mixed_policy_episode is True


def test_resolve_polar_slime_config_requires_agent_template() -> None:
    with pytest.raises(ValueError, match="agent spec"):
        resolve_polar_slime_config(_args(polar_task_template={}))


@pytest.mark.parametrize("value", [0, -1])
def test_resolve_polar_slime_config_rejects_invalid_poll_interval(value) -> None:
    with pytest.raises(ValueError, match="polar_poll_interval"):
        resolve_polar_slime_config(_args(polar_poll_interval=value))


def test_resolve_polar_slime_config_accepts_complete_fraction_threshold() -> None:
    config = resolve_polar_slime_config(
        _args(polar_min_complete_accept_fraction=0.8)
    )

    assert config.min_complete_accept_fraction == 0.8


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_resolve_polar_slime_config_rejects_invalid_complete_fraction(value) -> None:
    with pytest.raises(ValueError, match="polar_min_complete_accept_fraction"):
        resolve_polar_slime_config(_args(polar_min_complete_accept_fraction=value))


def test_resolve_polar_slime_config_accepts_drop_streak_limit() -> None:
    config = resolve_polar_slime_config(
        _args(polar_max_consecutive_dropped_groups=16)
    )

    assert config.max_consecutive_dropped_groups == 16


@pytest.mark.parametrize("value", [0, -1])
def test_resolve_polar_slime_config_rejects_invalid_drop_streak_limit(value) -> None:
    with pytest.raises(ValueError, match="polar_max_consecutive_dropped_groups"):
        resolve_polar_slime_config(
            _args(polar_max_consecutive_dropped_groups=value)
        )


def test_render_task_payload_resolves_args_and_sample_placeholders() -> None:
    args = _args()
    config = resolve_polar_slime_config(args)
    sample = SimpleNamespace(
        prompt="prompt",
        metadata={"image": "runtime:latest", "instance_id": "abc123"},
        group_index=9,
    )

    payload = render_task_payload(
        args=args,
        config=config,
        sample=sample,
        instruction="Fix the bug",
        rollout_id=2,
        task_position=0,
        num_rollouts=4,
    )

    assert payload["task_id"] == "task-2-9"
    assert payload["instruction"] == "Fix the bug"
    assert payload["num_samples"] == 4
    assert payload["agent"]["model_name"] == "openai/gpt-test"
    assert payload["runtime"]["image"] == "runtime:latest"
    assert payload["metadata"]["instance"] == "abc123"


def test_render_instruction_uses_optional_template() -> None:
    args = _args()
    config = resolve_polar_slime_config(args)

    rendered = render_instruction(
        args=args,
        config=config,
        sample=SimpleNamespace(metadata={}),
        prompt_text="Fix the bug",
        rollout_id=1,
        task_position=0,
        num_rollouts=1,
    )

    assert rendered == "Instruction: Fix the bug"


def test_resolve_sglang_router_base_url_requires_both_ip_and_port() -> None:
    assert resolve_sglang_router_base_url(_args()) == "http://127.0.0.1:30000"
    assert resolve_sglang_router_base_url(_args(sglang_router_port=None)) is None


def test_render_topology_template_emits_inference_block(tmp_path) -> None:
    topology_path = tmp_path / "topology.yaml"
    topology_path.write_text(
        """
rollout: {host: 127.0.0.1, port: 8080, public_url: http://127.0.0.1:8080}
gateway:
  nodes:
    - id: n1
      host: 127.0.0.1
      port: 8100
      public_url: http://127.0.0.1:8100
      model_served: Qwen/Qwen3.5-4B
      inference: {engine: sglang, base_url: http://127.0.0.1:8000}
""".strip()
    )
    rendered = render_topology_template(str(topology_path), _args())
    node = rendered["gateway"]["nodes"][0]
    assert node["inference"] == {"engine": "sglang", "base_url": "http://127.0.0.1:30000"}
    assert "sglang" not in node

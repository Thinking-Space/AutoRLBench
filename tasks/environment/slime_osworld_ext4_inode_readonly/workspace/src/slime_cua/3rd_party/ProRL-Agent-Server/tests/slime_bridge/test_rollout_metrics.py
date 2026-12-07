from __future__ import annotations

from types import SimpleNamespace

import copy

from slime_bridge.rollout import _polar_extra_metrics, _trace_format_outcome


def _sample(
    session_id: str,
    reward: float,
    *,
    status: str = "COMPLETED",
    placeholder: bool = False,
    parse_status: str | None = None,
    broken: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        reward={"score": reward},
        response_length=2,
        rollout_log_probs=[-0.1, -0.2],
        metadata={
            "polar": {
                "session_id": session_id,
                "session_status": status,
                "placeholder": placeholder,
                "trace_metadata": (
                    {
                        "qwen3vl_parse_status": parse_status,
                        "qwen3vl_broken": broken,
                    }
                    if parse_status is not None
                    else {}
                ),
                "timing": {
                    "register_to_init_queue_ms": 1.0,
                    "init_ms": 2.0,
                    "run_ms": 3.0,
                    "postrun_ms": 4.0,
                },
            },
        },
    )


def test_polar_reward_mean_completed_uses_unique_non_placeholder_sessions() -> None:
    samples = [
        _sample("completed-1", 1.0),
        _sample("completed-1", 1.0),
        _sample("completed-2", 0.0),
        _sample("timeout-1", 0.0, status="TIMEOUT", placeholder=True),
        _sample("empty-completed", 0.0, placeholder=True),
    ]
    metrics = _polar_extra_metrics(
        samples,
        rewards=[1.0, 1.0, 0.0, 0.0, 0.0],
        reward_key="score",
    )

    assert metrics["polar/reward_mean"] == 0.4
    assert metrics["polar/reward_mean_completed"] == 0.5
    assert metrics["polar/rollout_success_rate"] == 0.5


def test_polar_format_metrics_count_qwen3vl_parse_status() -> None:
    samples = [
        _sample("s1", 1.0, parse_status="ok"),
        _sample("s1", 1.0, parse_status="no_tool_call", broken=True),
    ]

    metrics = _polar_extra_metrics(samples, rewards=[1.0, 1.0], reward_key="score")

    assert metrics["polar/format/qwen3vl_total"] == 2.0
    assert metrics["polar/format/qwen3vl_broken"] == 1.0
    assert metrics["polar/format/qwen3vl_broken_fraction"] == 0.5
    assert metrics["polar/format/qwen3vl_status/ok"] == 1.0
    assert metrics["polar/format/qwen3vl_status/no_tool_call"] == 1.0
    assert round(metrics["polar/logprob/rollout_abs_mean"], 6) == 0.15
    assert metrics["polar/format/trace_count"] == 2
    assert metrics["polar/format/broken_fraction"] == 0.5


def test_mage_hybrid_format_and_error_rates_do_not_look_like_success() -> None:
    samples = [_sample("failed", 0, status="ERROR"), _sample("failed", 0, status="ERROR"), _sample("ok", 1)]
    for index, sample in enumerate(samples):
        broken = index < 2
        sample.loss_mask = [0, 0] if broken else [1, 1]
        sample.metadata["polar"]["trace_metadata"] = {
            "agent_type": "mage_hybrid", "format_parse_status": "bad_tool_call_json" if broken else "ok",
            "format_broken": broken,
        }
    before = copy.deepcopy(samples)
    metrics = _polar_extra_metrics(samples, rewards=[0, 0, 1], reward_key="score")
    assert metrics["polar/format/trace_count"] == 3
    assert metrics["polar/format/broken_fraction"] == 2 / 3
    assert metrics["polar/format/status/bad_tool_call_json"] == 2
    assert "polar/format/qwen3vl_total" not in metrics
    assert metrics["polar/session/count"] == 2
    assert metrics["polar/session/error_rate"] == 0.5
    assert metrics["polar/session/completed_rate"] == 0.5
    assert metrics["polar/session/trainable_rate"] == 0.5
    assert metrics["polar/session/nonempty_capture_rate"] == 1
    assert [s.__dict__ for s in samples] == [s.__dict__ for s in before]


def test_all_error_captured_batch_has_zero_completed_and_trainable_rates() -> None:
    samples = [_sample(f"error-{i}", 0, status="ERROR") for i in range(8)]
    for sample in samples:
        sample.loss_mask = [0, 0]
        sample.metadata["polar"]["trace_metadata"] = {"mage_parse_status": "bad_tool_call_json", "mage_broken": True}
    metrics = _polar_extra_metrics(samples, rewards=[0] * 8, reward_key="score")
    assert metrics["polar/session/error_rate"] == 1
    assert metrics["polar/session/completed_rate"] == 0
    assert metrics["polar/session/trainable_rate"] == 0
    assert metrics["polar/format/broken_fraction"] == 1
    assert metrics["polar/rollout_success_rate"] == 1  # historical capture-only definition


def test_canonical_format_metadata_takes_precedence_and_fallbacks_are_supported() -> None:
    assert _trace_format_outcome({}) is None
    assert _trace_format_outcome({"format_parse_status": None, "format_broken": None}) == ("unknown", True)
    assert _trace_format_outcome({"mage_parse_status": "ok", "mage_broken": False}) == ("ok", False)
    assert _trace_format_outcome({"fara15_parse_status": "no_tool_call", "fara15_broken": True}) == ("no_tool_call", True)
    assert _trace_format_outcome({"format_parse_status": "bad_tool_call_json", "format_broken": True,
                                  "qwen3vl_parse_status": "ok", "qwen3vl_broken": False}) == ("bad_tool_call_json", True)

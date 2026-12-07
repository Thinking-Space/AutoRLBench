import json
from types import SimpleNamespace

from slime.observability.lightweight_debug import (
    append_lightweight_debug,
    build_rollout_group_records,
)


def test_append_lightweight_debug_is_opt_in(monkeypatch, tmp_path):
    path = tmp_path / "events.jsonl"
    monkeypatch.delenv("SLIME_CUA_LIGHT_DEBUG_JSONL", raising=False)
    append_lightweight_debug({"record_type": "ignored"})
    assert not path.exists()


def test_append_lightweight_debug_writes_jsonl(monkeypatch, tmp_path):
    path = tmp_path / "nested" / "events.jsonl"
    monkeypatch.setenv("SLIME_CUA_LIGHT_DEBUG_JSONL", str(path))
    append_lightweight_debug({"record_type": "train_step", "grad_norm": 1.25})
    append_lightweight_debug(
        {
            "record_type": "trainer_perf",
            "timing_ms": {"ref_log_probs": 3.0},
            "nonfinite": float("nan"),
        }
    )

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["record_type"] for row in rows] == ["train_step", "trainer_perf"]
    assert rows[0]["grad_norm"] == 1.25
    assert rows[1]["timing_ms"]["ref_log_probs"] == 3.0
    assert rows[1]["nonfinite"] is None
    assert all("timestamp_utc" in row and "pid" in row for row in rows)


class _Sample:
    def __init__(self, *, session_id, trace_index, reward):
        self.group_index = 7
        self.session_id = session_id
        self._reward = reward
        self.metadata = {
            "polar": {
                "task_id": "task-1",
                "session_id": session_id,
                "session_status": "COMPLETED",
                "node_id": "cpu-0",
                "group_id": 3,
                "rollout_step": 11,
                "policy_version": 10,
                "trace_index": trace_index,
                "timing": {"run_ms": 12.0},
                "bridge_timing_ms": {"task_submit_and_terminal_wait": 20.0},
                "result_metadata": {"metadata": {"domain": "gimp"}},
                "trace_metadata": {
                    "example_id": "example-123",
                    "osworld_task_id": "osworld-123",
                },
                "trajectory_metadata": {"trace_count": 2},
            }
        }

    def get_reward_value(self, args):
        assert args.reward_key == "score"
        return self._reward


def test_rollout_group_summary_deduplicates_episode_traces():
    samples = [
        _Sample(session_id="episode-a", trace_index=0, reward=1.0),
        _Sample(session_id="episode-a", trace_index=1, reward=1.0),
        _Sample(session_id="episode-b", trace_index=0, reward=0.0),
    ]
    records = build_rollout_group_records(
        samples, SimpleNamespace(reward_key="score"), rollout_id=12
    )

    assert len(records) == 1
    record = records[0]
    assert record["task_id"] == "task-1"
    assert record["domain"] == "gimp"
    assert record["example_id"] == "example-123"
    assert record["osworld_task_id"] == "osworld-123"
    assert record["group_id"] == 3
    assert record["episode_count"] == 2
    assert record["trace_count"] == 4
    assert record["reward_values"] == [1.0, 0.0]
    assert record["reward_mean"] == 0.5
    assert [episode["observed_trace_count"] for episode in record["episodes"]] == [2, 1]

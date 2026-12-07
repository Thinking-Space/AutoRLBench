from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.polar.prepare_osworld_slime_data import _load_specs


def test_load_task_set_json_preserves_domain_and_task_order(tmp_path) -> None:
    path = tmp_path / "tasks.json"
    path.write_text(
        json.dumps({"writer": ["w2", "w1"], "chrome": ["c1"]}),
        encoding="utf-8",
    )
    assert _load_specs(None, 0, str(path)) == [
        ("writer", "w2"),
        ("writer", "w1"),
        ("chrome", "c1"),
    ]


def test_load_task_set_json_honors_limit(tmp_path) -> None:
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps({"os": ["a", "b", "c"]}), encoding="utf-8")
    assert _load_specs(None, 2, str(path)) == [("os", "a"), ("os", "b")]


def test_load_task_set_json_rejects_duplicates(tmp_path) -> None:
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps({"os": ["a", "a"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        _load_specs(None, 0, str(path))

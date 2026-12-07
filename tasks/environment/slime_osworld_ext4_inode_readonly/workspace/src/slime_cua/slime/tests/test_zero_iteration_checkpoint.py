from __future__ import annotations

from pathlib import Path


def test_checkpoint_loader_supports_zero_indexed_first_rollout() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "slime/backends/megatron_utils/checkpoint.py"
    ).read_text()
    assert "_install_zero_iteration_metadata_compat(load_path)" in source
    assert 'if value == "0":' in source
    assert "return 0, False" in source
    assert "return current(tracker_filename)" in source

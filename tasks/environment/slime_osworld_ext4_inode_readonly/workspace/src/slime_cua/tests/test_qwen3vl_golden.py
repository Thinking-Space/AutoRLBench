from __future__ import annotations

import hashlib
from pathlib import Path


EXPECTED_QWEN3VL_AGENT_SHA256 = "4deb709ea244adfaaf09123ea22d13833d8726829c740f5500f2a41e1dd756b8"


def test_qwen3vl_agent_file_remains_golden() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "3rd_party"
        / "Custom-OSWorld-Verified"
        / "mm_agents"
        / "qwen3vl_agent.py"
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == EXPECTED_QWEN3VL_AGENT_SHA256

from __future__ import annotations

import subprocess
from pathlib import Path


def test_upload_osworld_rollout_artifacts() -> None:
    repo = Path(__file__).resolve().parents[1]
    subprocess.run(
        [str(repo / "tests" / "test_upload_osworld_rollout_artifacts.sh")],
        cwd=repo,
        check=True,
        timeout=120,
    )

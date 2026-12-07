from __future__ import annotations

import subprocess
from pathlib import Path


def test_osworld_artifact_uploader() -> None:
    repo = Path(__file__).resolve().parents[1]
    subprocess.run(
        [str(repo / "tests" / "test_osworld_artifact_uploader.sh")],
        cwd=repo,
        check=True,
        timeout=180,
    )

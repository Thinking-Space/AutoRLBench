from __future__ import annotations

import subprocess
from pathlib import Path


def test_run_osworld_eval_launcher() -> None:
    repo = Path(__file__).resolve().parents[1]
    subprocess.run(
        [str(repo / "tests" / "test_run_osworld_eval_launcher.sh")],
        cwd=repo,
        check=True,
        # The shell suite intentionally waits through multiple process-group
        # teardown/identity races; slower loaded hosts can legitimately take
        # several minutes without a deadlock.
        timeout=600,
    )

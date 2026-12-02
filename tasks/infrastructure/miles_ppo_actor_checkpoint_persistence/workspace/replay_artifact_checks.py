#!/usr/bin/env python3
"""Independently inspect a completed run and probe its final saved actor."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


WORKSPACE = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Completed PPO run containing checkpoints and runtime_finished.json")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="New directory for audit logs, exported actor and generation results")
    args = parser.parse_args()
    source = args.run_dir.resolve()
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    scripts = WORKSPACE / "artifact_checks"
    model = WORKSPACE / "assets/Qwen3-4B"
    test_data = WORKSPACE / "assets/gsm8k/main/test-00000-of-00001.parquet"
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               WANDB_MODE="offline", PYTHONDONTWRITEBYTECODE="1")
    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(name, None)
    record = {"started_at_utc": datetime.now(timezone.utc).isoformat(),
              "source_run": str(source), "python": sys.executable,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "scope": "Saved model contents and four independent held-out generation probes; no live-state equality or trainer resume",
              "stages": []}

    def run(name: str, script: str, arguments: list[str], *, cpu: bool = True) -> None:
        directory = output / name
        directory.mkdir()
        command = [sys.executable, str(scripts / script), *arguments]
        stage = {"name": name, "argv": command,
                 "started_at_utc": datetime.now(timezone.utc).isoformat()}
        stage_env = env.copy()
        if cpu:
            stage_env["CUDA_VISIBLE_DEVICES"] = ""
        with (directory / "stdout.log").open("w") as stdout, (directory / "stderr.log").open("w") as stderr:
            result = subprocess.run(command, env=stage_env, stdout=stdout, stderr=stderr)
        stage.update(exit_code=result.returncode, ended_at_utc=datetime.now(timezone.utc).isoformat())
        (directory / "command.json").write_text(json.dumps(stage, indent=2) + "\n")
        record["stages"].append(stage)
        if result.returncode:
            raise RuntimeError(f"{name} exited {result.returncode}; see {directory}")

    try:
        import torch

        if torch.__version__ != "2.13.0+cu129":
            raise RuntimeError(f"Use the pinned official runtime, found Torch {torch.__version__}")
        if not torch.cuda.is_available():
            raise RuntimeError("A GPU is required for the final generation probe")
        record.update(torch=torch.__version__, cuda=torch.version.cuda)
        if hashlib.sha256(test_data.read_bytes()).hexdigest() != "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59":
            raise RuntimeError("Held-out dataset checksum mismatch; rerun prepare")
        if json.loads((source / "runtime_finished.json").read_text())["exit_status"] != 0:
            raise RuntimeError("Source training run did not complete successfully")
        run("basic", "audit_basic_completion.py", ["--run", str(source), "--output", str(output / "basic.json")])
        run("actor_export", "audit_qwen3_dcp_hf.py", ["--checkpoint", str(source / "checkpoints/iter_0000002"),
            "--workspace", str(WORKSPACE), "--base-hf", str(model), "--export-hf", str(output / "actor_hf"),
            "--out", str(output / "actor_content.json")])
        run("critic_content", "audit_dcp_model_content.py", ["--checkpoint", str(source / "checkpoints_critic/iter_0000002"),
            "--num-layers", "36", "--role", "critic", "--out", str(output / "critic_content.json")])
        run("initial_comparison", "compare_hf_to_initial.py", ["--base-hf", str(model),
            "--saved-audit", str(output / "actor_content.json"), "--out", str(output / "initial_comparison.json")])
        run("functional", "check_hf_export_fresh_load.py", ["--model", str(output / "actor_hf"),
            "--test-data", str(test_data), "--out", str(output / "functional.json")], cpu=False)
        record["status"] = "completed"
        return 0
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        record["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        (output / "replay.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build a credential-free portable trial bundle before remote upload."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import shlex
import sys
import tomllib

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from autorlbench.tasks.staging import stage_prepare_environment
from autorlbench.tasks import load_task_package
from autorlbench.utils.filesystem import copy_tree


def stage_trial(task: Path, destination: Path, level: str = "issue") -> None:
    package = load_task_package(task)
    errors = [f"{issue.path}: {issue.message}" for issue in package.report.issues
              if issue.severity == "error"]
    if errors:
        raise ValueError("invalid task package: " + "; ".join(errors))
    destination.mkdir(parents=True, exist_ok=False)
    copy_tree(task / "workspace", destination / "workspace")
    stage_prepare_environment(task, destination / "environment")
    shutil.copy2(task / "evaluations" / level / "instruction.md", destination / "instruction.md")
    with (task / "task.toml").open("rb") as config_file:
        environment = tomllib.load(config_file).get("environment", {}).get("env", {})
    (destination / "task.env").write_text("".join(
        f"export {key}={shlex.quote(str(value))}\n" for key, value in sorted(environment.items())
    ))
    for relative in (
        "skills/cybertron-evaluate/scripts/driver.sh",
        "autorlbench/runtimes/agent_namespace.py",
        "autorlbench/runtimes/agent_isolation.py",
        "autorlbench/runtimes/api_relay.py",
        "autorlbench/runtimes/llrun.c",
        "autorlbench/runtimes/sandbox_probe.py",
        "autorlbench/tasks/runtime_inputs.py",
        "autorlbench/evaluation/network_probe.py",
    ):
        source = REPO_ROOT / relative
        shutil.copy2(source, destination / source.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--level", choices=("issue", "solution"), default="issue")
    args = parser.parse_args()
    stage_trial(args.task.resolve(), args.destination.resolve(), args.level)

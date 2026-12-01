"""Verify private construction inputs and emit only declared runtime files.

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import sys
from pathlib import Path


def record(path: Path) -> dict:
    payload = path.read_bytes()
    return {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def regular_files(root: Path) -> set[str]:
    result = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("private preparation inputs cannot contain symlinks")
        if path.is_file():
            result.add(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise ValueError("private preparation inputs contain a special file")
    return result


def contained_file(root: Path, relative: str) -> Path:
    name = Path(relative)
    if name.is_absolute() or not name.parts or ".." in name.parts:
        raise ValueError("unsafe preparation file name")
    path = root / name
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError("missing or redirected preparation file")
    return path


def main():
    private = (Path(os.environ["AUTORLBENCH_ENVIRONMENT"]) / "private").resolve(strict=True)
    prepared = Path(os.environ["AUTORLBENCH_PREPARED"]).resolve(strict=True)
    source = private / "source_snapshot/experiment"
    destination = prepared / "experiment"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("refusing to replace prepared experiment assets")
    if destination.is_relative_to(private) or private.is_relative_to(prepared):
        raise ValueError("private construction inputs and runtime outputs must be separate")
    inventory = json.loads((private / "source_inventory.json").read_text())
    if regular_files(source) != set(inventory["files"]):
        raise ValueError("private source snapshot members differ from its inventory")
    for relative, expected in inventory["files"].items():
        if record(contained_file(source, relative)) != expected:
            raise ValueError("private source snapshot hash mismatch: " + relative)

    # Check the original public source and dataset recipe before slimming them.
    sys.path.insert(0, str(source / "pipeline"))
    from runtime_probe import verify_data
    from source_manifest import verify
    verify(source / "public_source/verl", source / "pipeline/official_source_manifest.json")
    verify_data(source / "data/neutral_state_v1")

    plan = json.loads((private / "runtime_plan.json").read_text())
    inputs = []
    for relative, entry in sorted(plan["files"].items()):
        name = Path(relative)
        if name.is_absolute() or not name.parts or ".." in name.parts:
            raise ValueError("unsafe runtime output name")
        path = contained_file(private, entry["input"])
        if record(path) != {"bytes": entry["bytes"], "sha256": entry["sha256"]}:
            raise ValueError("runtime construction input hash mismatch: " + relative)
        inputs.append((name, path))
    override_inputs = {entry["input"].removeprefix("runtime_overrides/")
                       for entry in plan["files"].values()
                       if entry["input"].startswith("runtime_overrides/")}
    if regular_files(private / "runtime_overrides") != override_inputs:
        raise ValueError("runtime overrides differ from the declared construction plan")
    for relative, path in inputs:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        target.chmod(0o755 if path.stat().st_mode & stat.S_IXUSR else 0o644)
    if regular_files(destination) != set(plan["files"]):
        raise ValueError("emitted runtime members differ from the declared plan")
    print(json.dumps({"prepared_runtime_files": len(inputs),
                      "private_source_files_verified": len(inventory["files"])}))


if __name__ == "__main__":
    main()

"""Verify the exact public source files delivered for offline execution.

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def record(path: Path) -> dict:
    payload = path.read_bytes()
    return {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def index() -> dict:
    result = json.loads(Path(__file__).with_name("runtime_assets.json").read_text())
    if result.get("schema_version") != 1:
        raise ValueError("unsupported runtime asset index")
    return result


def verify_files(root: Path, files: dict) -> None:
    root = root.resolve(strict=True)
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("runtime assets must be regular files")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise ValueError("runtime assets contain a special file")
    if actual != set(files):
        raise ValueError("runtime asset members differ from the pinned index")
    for name, expected in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe runtime asset path")
        path = root / relative
        if record(path) != expected:
            raise ValueError("runtime asset hash mismatch: " + name)


def verify_source(source: Path) -> dict:
    manifest = index()["source"]
    if (manifest["url"] != "https://github.com/verl-project/verl.git"
            or manifest["commit"] != "d62da4950573d7a4b7ef2362337952e7ab59e78d"):
        raise ValueError("runtime source revision differs from the selected public pin")
    verify_files(source, manifest["files"])
    return {"source": manifest["url"], "pin": manifest["commit"],
            "verified_files": len(manifest["files"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify_source(args.source)))

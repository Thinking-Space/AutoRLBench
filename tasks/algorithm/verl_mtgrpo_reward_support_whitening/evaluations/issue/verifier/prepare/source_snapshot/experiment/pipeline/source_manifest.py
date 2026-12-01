"""Verify a full public source snapshot even when its .git is not shipped.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

PUBLIC_URL = "https://github.com/verl-project/verl.git"
PUBLIC_PIN = "d62da4950573d7a4b7ef2362337952e7ab59e78d"


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def record(path: Path) -> dict:
    content = path.read_bytes()
    return {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def create(root: Path, manifest: Path) -> dict:
    if git(root, "rev-parse", "HEAD") != PUBLIC_PIN:
        raise ValueError("public source HEAD does not match the fixed veRL pin")
    if git(root, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("tracked public source files have modifications")
    names = git(root, "ls-files", "-z").split("\0")
    files = {name: record(root / name) for name in names if name}
    result = {"url": PUBLIC_URL, "commit": PUBLIC_PIN, "files": files}
    manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def verify(root: Path, manifest: Path) -> dict:
    result = json.loads(manifest.read_text(encoding="utf-8"))
    if result["url"] != PUBLIC_URL or result["commit"] != PUBLIC_PIN:
        raise ValueError("source manifest does not identify the selected official veRL revision")
    for name, expected in result["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"missing or unsafe public source file: {name}")
        if record(path) != expected:
            raise ValueError(f"public source byte/hash mismatch: {name}")
    if (root / ".git").exists():
        if git(root, "rev-parse", "HEAD") != PUBLIC_PIN:
            raise ValueError("public source HEAD differs from manifest")
        if git(root, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError("tracked public source files have modifications")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("create", "verify"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    result = globals()[args.operation](args.source.resolve(), args.manifest.resolve())
    print(json.dumps({"source": result["url"], "pin": result["commit"],
                      "verified_files": len(result["files"])}))

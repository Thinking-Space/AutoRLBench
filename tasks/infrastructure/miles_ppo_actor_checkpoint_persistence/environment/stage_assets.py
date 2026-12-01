#!/usr/bin/env python3
"""Seed pinned caches, verify bytes, then use the unchanged shared HF helper."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import fetch_hf


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verify(directory: Path, asset: dict) -> None:
    for entry in asset["files"]:
        path = directory / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise RuntimeError(f"Missing or wrong-sized asset: {path}")
        if digest(path) != entry["sha256"]:
            raise RuntimeError(f"Asset checksum mismatch: {path}")


def main() -> None:
    environment = Path(__file__).resolve().parent
    workspace = Path(os.environ["AUTORLBENCH_WORKSPACE"])
    manifest = json.loads((environment / "asset_manifest.json").read_text())
    for asset in manifest["assets"]:
        alias = f"{asset['repo']}-{asset['revision']}"
        cache = fetch_hf.repo_cache_dir(asset["repo"], asset["type"], alias)
        if not cache.is_dir():
            from huggingface_hub import snapshot_download

            fetch_hf._force_disable_xet()
            temporary = cache.with_name(cache.name + ".pinned-partial")
            temporary.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id=asset["repo"],
                repo_type=asset["type"],
                revision=asset["revision"],
                allow_patterns=[entry["path"] for entry in asset["files"]],
                local_dir=temporary,
            )
            verify(temporary, asset)
            shutil.rmtree(temporary / ".cache", ignore_errors=True)
            os.replace(temporary, cache)
        verify(cache, asset)
        destination = workspace / "assets" / asset["directory"]
        subprocess.run(
            [sys.executable, str(environment / "fetch_hf.py"), "--repo", asset["repo"],
             "--type", asset["type"], "--cache-as", alias, "--dest", str(destination)],
            check=True,
        )
        verify(destination, asset)
    print("Pinned model and dataset verified and staged.")


if __name__ == "__main__":
    main()

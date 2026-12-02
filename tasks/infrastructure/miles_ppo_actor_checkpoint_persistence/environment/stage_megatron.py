#!/usr/bin/env python3
"""Stage verified source without replacing any compiled image package."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path


def main() -> None:
    environment = Path(__file__).resolve().parent
    manifest = json.loads((environment / "megatron_manifest.json").read_text())
    source = environment / "megatron_source"
    destination = Path(os.environ["AUTORLBENCH_PREPARED"]) / "pysite"
    destination.mkdir(parents=True, exist_ok=True)
    for entry in manifest["files"]:
        path = source / entry["path"]
        content = path.read_bytes()
        if len(content) != entry["bytes"] or hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise RuntimeError(f"Source checksum mismatch: {path}")
        target = destination / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    (destination / "SOURCE_REVISION").write_text(manifest["revision"] + "\n")
    print(f"Staged Megatron source revision {manifest['revision']}.")


if __name__ == "__main__":
    main()

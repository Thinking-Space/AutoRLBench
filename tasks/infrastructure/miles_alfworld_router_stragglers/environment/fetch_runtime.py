#!/usr/bin/env python3
"""Fetch the exact public wheels and source archive declared by runtime_assets.json."""
from __future__ import annotations
import hashlib
import json
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

manifest = Path(__file__).resolve().parent / "runtime_assets.json"
destination = Path(sys.argv[1])
destination.mkdir(parents=True, exist_ok=True)
rows = json.loads(manifest.read_text(encoding="utf-8"))
if not rows or len({row["name"] for row in rows}) != len(rows):
    raise SystemExit("runtime asset manifest is empty or has duplicate names")

def valid(path: Path, row: dict) -> bool:
    if not path.is_file() or path.stat().st_size != row["size"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest() == row["sha256"]

def fetch(row: dict) -> str:
    name = row["name"]
    if Path(name).name != name or not row["url"].startswith("https://"):
        raise ValueError(f"invalid runtime asset row: {name!r}")
    target = destination / name
    if not valid(target, row):
        partial = target.with_name(target.name + ".partial")
        partial.unlink(missing_ok=True)
        with urllib.request.urlopen(row["url"], timeout=180) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        if not valid(partial, row):
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"runtime asset integrity check failed: {name}")
        partial.replace(target)
    return f"verified {name} ({row['size']} bytes, sha256={row['sha256']})"

with ThreadPoolExecutor(max_workers=4) as pool:
    for message in pool.map(fetch, rows):
        print(message, flush=True)

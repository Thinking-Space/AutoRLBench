#!/usr/bin/env python3
"""Stage hash-pinned pure Python dependencies into a private target directory."""
from __future__ import annotations

import argparse
import email.parser
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile

BINARY_SUFFIXES = (".so", ".pyd", ".dll", ".dylib", ".exe", ".a", ".lib", ".o", ".cubin", ".ptx")
BINARY_MAGIC = (b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xce", b"\xca\xfe\xba\xbe")


def validate_payload(name: str, data: bytes) -> None:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or name.lower().endswith(BINARY_SUFFIXES):
        raise RuntimeError("Disallowed payload: " + name)
    if data[:4] in BINARY_MAGIC or data[:2] == b"MZ":
        raise RuntimeError("Compiled payload: " + name)


def inspect_wheel(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        metadata = [name for name in names if name.endswith(".dist-info/WHEEL")]
        if len(metadata) != 1:
            raise RuntimeError("Expected one wheel metadata record: " + path.name)
        fields = email.parser.Parser().parsestr(archive.read(metadata[0]).decode())
        tags = fields.get_all("Tag", [])
        if fields.get("Root-Is-Purelib", "").lower() != "true" or not tags or any(not tag.endswith("-none-any") for tag in tags):
            raise RuntimeError("Wheel is not platform-independent pure Python: " + path.name)
        for name in names:
            validate_payload(name, b"" if name.endswith("/") else archive.read(name))


def fetch(row: dict, destination: Path, local_assets: Path | None, cache_dir: Path | None) -> None:
    if urllib.parse.urlsplit(row["url"]).scheme != "https" or urllib.parse.urlsplit(row["url"]).hostname != "files.pythonhosted.org":
        raise RuntimeError("Unexpected asset origin")
    cached = cache_dir / row["filename"] if cache_dir is not None else None
    if local_assets is not None:
        source = local_assets / row["filename"]
        shutil.copyfile(source, destination)
    elif cached is not None and cached.is_file():
        shutil.copyfile(cached, destination)
    else:
        with urllib.request.urlopen(row["url"], timeout=90) as response, destination.open("wb") as output:
            if urllib.parse.urlsplit(response.url).hostname != "files.pythonhosted.org":
                raise RuntimeError("Unexpected redirect origin")
            shutil.copyfileobj(response, output)
    if destination.stat().st_size != row["bytes"] or hashlib.sha256(destination.read_bytes()).hexdigest() != row["sha256"]:
        raise RuntimeError("Asset size/hash mismatch: " + row["filename"])
    if cached is not None and not cached.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=".download-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(destination.read_bytes())
        os.replace(temporary, cached)


def build_pure_wheel(source: Path, row: dict, working: Path) -> Path:
    tree = working / "source"
    tree.mkdir()
    with tarfile.open(source) as archive:
        members = archive.getmembers()
        for member in members:
            if not (member.isfile() or member.isdir()):
                raise RuntimeError("Unsupported source archive entry: " + member.name)
            validate_payload(member.name, archive.extractfile(member).read() if member.isfile() else b"")
        archive.extractall(tree, members=members)
    roots = list(tree.iterdir())
    if len(roots) != 1 or not (roots[0] / "setup.py").is_file():
        raise RuntimeError("Unexpected source layout")
    dist = working / "dist"
    environment = os.environ.copy()
    environment.update(row.get("build_env", {}))
    environment.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    command = [sys.executable, "-B", "setup.py", *row.get("build_args", []), "bdist_wheel", "--dist-dir", str(dist)]
    subprocess.run(command, cwd=roots[0], env=environment, check=True, timeout=180)
    wheels = list(dist.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError("Expected one built pure wheel")
    inspect_wheel(wheels[0])
    return wheels[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--local-assets", type=Path, help="Optional hash-verified offline cache, flattened by filename")
    parser.add_argument("--cache-dir", type=Path, help="Prepare-only persistent cache; every hit is size/hash checked")
    args = parser.parse_args()
    if args.target.exists():
        parser.error("--target must not exist; use a new prepared directory")
    manifest = json.loads(args.manifest.read_text())
    args.target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="python-layer-", dir=args.target.parent) as temporary:
        temporary = Path(temporary)
        wheels = []
        for index, row in enumerate(manifest["assets"]):
            filename = row["filename"]
            if Path(filename).name != filename:
                raise RuntimeError("Asset filename is not a basename")
            path = temporary / filename
            print("[prepare] verifying " + filename, flush=True)
            fetch(row, path, args.local_assets, args.cache_dir)
            if row["kind"] == "wheel":
                inspect_wheel(path)
                wheels.append(path)
            elif row["kind"] == "sdist":
                working = temporary / ("build-" + str(index))
                working.mkdir()
                wheels.append(build_pure_wheel(path, row, working))
            else:
                raise RuntimeError("Unknown asset kind")
        target = temporary / "pysite"
        subprocess.run([sys.executable, "-B", "-m", "pip", "install", "--no-index", "--no-deps", "--no-compile", "--target", str(target), *map(str, wheels)], check=True, timeout=180)
        # Nothing from the private fetch/build trees is exposed to later stages.
        target.rename(args.target)
    print("Staged pure Python dependency layer; compiled image packages unchanged.")


if __name__ == "__main__":
    main()

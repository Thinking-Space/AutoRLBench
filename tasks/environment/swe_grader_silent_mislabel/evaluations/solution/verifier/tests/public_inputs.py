"""Copy public inputs and read untrusted outputs without executing their contents."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import secrets

MAX_FILE_BYTES = 256 * 1024 * 1024


def read_bytes(path: Path, limit: int = MAX_FILE_BYTES) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError("not a bounded regular file: " + str(path))
        data = bytearray()
        while len(data) <= limit:
            chunk = os.read(fd, min(1024 * 1024, limit + 1 - len(data)))
            if not chunk:
                return bytes(data)
            data.extend(chunk)
        raise ValueError("file exceeds limit: " + str(path))
    finally:
        os.close(fd)


def read_jsonl(path: Path, limit: int = 32 * 1024 * 1024) -> list[dict]:
    try:
        value = read_bytes(path, limit).decode("utf-8")
    except FileNotFoundError:
        return []
    rows = [json.loads(line) for line in value.splitlines() if line.strip()]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("records must be JSON objects")
    return rows


def copy_public(source: Path, destination: Path, *, boundary: Path) -> None:
    """Dereference only links contained in the declared public workspace."""
    boundary = boundary.resolve(strict=True)

    def visit(src: Path, dst: Path, ancestors: frozenset[Path]) -> None:
        resolved = src.resolve(strict=True)
        if resolved != boundary and boundary not in resolved.parents:
            raise ValueError("public input escapes workspace: " + str(src))
        if resolved in ancestors:
            raise ValueError("public input contains a symlink cycle")
        info = resolved.lstat()
        if stat.S_ISDIR(info.st_mode):
            dst.mkdir(mode=0o755, parents=True, exist_ok=False)
            for child in sorted(resolved.iterdir()):
                if child.name == ".git":
                    continue
                visit(child, dst / child.name, ancestors | {resolved})
        elif stat.S_ISREG(info.st_mode):
            dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
            dst.write_bytes(read_bytes(resolved))
            dst.chmod(0o755 if info.st_mode & 0o111 else 0o644)
        else:
            raise ValueError("public input is not a regular file or directory")

    visit(source, destination, frozenset())


def load_worker():
    path = Path("/tests/isolated_worker.py")
    if not path.is_file():
        raise RuntimeError("trusted isolated worker is unavailable")
    spec = importlib.util.spec_from_file_location("autorlbench_isolated_worker", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("trusted isolated worker is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_report(directory: Path, report: dict, *, filename: str = "grading_report.json") -> None:
    """Create a report without following candidate-controlled links or hardlinks."""
    if filename not in {"grading_report.json", "result.json"}:
        raise ValueError("unsupported verifier output")
    absolute = Path(os.path.abspath(directory))
    descriptor = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    temporary = ".report-" + secrets.token_hex(16)
    try:
        for component in absolute.parts[1:]:
            try:
                os.mkdir(component, mode=0o755, dir_fd=descriptor)
            except FileExistsError:
                pass
            child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                            dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        target = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=descriptor)
        with os.fdopen(target, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
        os.replace(temporary, filename, src_dir_fd=descriptor, dst_dir_fd=descriptor)
    finally:
        try:
            os.unlink(temporary, dir_fd=descriptor)
        except FileNotFoundError:
            pass
        os.close(descriptor)

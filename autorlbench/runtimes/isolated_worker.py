"""Trusted verifier client for disposable CPU/GPU candidate containers.

Only explicitly exported public inputs cross the Unix-socket protocol. The
Docker daemon, private expected values and grader credentials never enter the
worker. This module is standalone so Harbor can copy it to /tests.
"""
from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import socket
import stat
import subprocess
import tarfile

SOCKET = "/run/autorlbench-worker/control.sock"
MAX_HEADER = 1024 * 1024
MAX_TRANSFER = 1024 ** 4
MAX_MEMBERS = 2_000_000


def read_header(stream):
    line = stream.readline(MAX_HEADER + 1)
    if len(line) > MAX_HEADER or not line.endswith(b"\n"):
        raise RuntimeError("invalid isolated worker protocol header")
    value = json.loads(line)
    if not isinstance(value, dict):
        raise RuntimeError("isolated worker header must be an object")
    return value


def write_header(stream, value):
    line = json.dumps(value, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    if len(line) > MAX_HEADER:
        raise ValueError("isolated worker request is too large")
    stream.write(line)
    stream.flush()


def export_tree(archive, source, name, *, boundary=None, ancestors=()):
    """Flatten safe internal links; never serialize device nodes or host paths."""
    source = Path(source)
    boundary = source.resolve(strict=True) if boundary is None else boundary
    resolved = source.resolve(strict=True)
    if resolved != boundary and boundary not in resolved.parents:
        raise RuntimeError("public worker input link escapes its export")
    if resolved in ancestors:
        raise RuntimeError("cyclic worker input link")
    mode = resolved.stat().st_mode
    info = tarfile.TarInfo(name)
    info.mode = stat.S_IMODE(mode) & 0o777
    info.mtime = 946684800
    if stat.S_ISDIR(mode):
        info.type = tarfile.DIRTYPE
        archive.addfile(info)
        for child in sorted(resolved.iterdir()):
            export_tree(archive, child, name + "/" + child.name,
                        boundary=boundary, ancestors=(*ancestors, resolved))
    elif stat.S_ISREG(mode):
        descriptor = os.open(resolved, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as handle:
            current = os.fstat(handle.fileno())
            if not stat.S_ISREG(current.st_mode):
                raise RuntimeError("worker input changed during export")
            info.size = current.st_size
            archive.addfile(info, handle)
    else:
        raise RuntimeError("special file in worker inputs")


def extract_tree(stream, destination, *, allowed_roots):
    """Extract only regular files/directories into a fresh, private tree."""
    destination = Path(destination)
    if destination.is_symlink() or not destination.is_dir() or any(destination.iterdir()):
        raise RuntimeError("worker transfer destination must be a fresh directory")
    total, count = 0, 0
    seen = set()
    with tarfile.open(fileobj=stream, mode="r|*") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if (not path.parts or path.is_absolute() or ".." in path.parts
                    or path.parts[0] not in allowed_roots or str(path) in seen
                    or not (member.isfile() or member.isdir())
                    or member.size < 0):
                raise RuntimeError("unsafe isolated worker archive")
            seen.add(str(path))
            count += 1
            total += member.size
            if count > MAX_MEMBERS or total > MAX_TRANSFER:
                raise RuntimeError("isolated worker transfer exceeds limits")
            target = destination.joinpath(*path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if member.isdir():
                target.mkdir(exist_ok=True)
            else:
                descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(descriptor, "wb") as out, archive.extractfile(member) as incoming:
                    remaining = member.size
                    while remaining:
                        chunk = incoming.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise RuntimeError("truncated isolated worker file")
                        out.write(chunk)
                        remaining -= len(chunk)
            target.chmod((member.mode & 0o777) | (0o700 if member.isdir() else 0o400))
    return total


def run_worker(command, *, inputs, output_dir, env=None, cwd="/workspace", timeout=120, gpus=False):
    """Run candidate code and return a CompletedProcess after verified shutdown.

    inputs maps grader-local paths to /workspace or /inputs/<name>. Inputs are
    read-only; /outputs is fresh and writable. output_dir receives only regular
    output files. RuntimeError denotes infrastructure/isolation failure;
    TimeoutExpired denotes a stopped candidate exceeding its budget.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_dir.is_symlink() or any(output_dir.iterdir()):
        raise ValueError("worker output directory must be empty")
    if isinstance(command, (str, bytes)) or not command:
        raise ValueError("worker command must be an argument list")
    request = {"version": 1, "command": list(command), "targets": list(inputs.values()),
               "env": dict(env or {}), "cwd": cwd, "timeout": timeout, "gpus": bool(gpus)}
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(float(timeout) + 1800)
            connection.connect(SOCKET)
            with connection.makefile("rwb") as stream:
                write_header(stream, request)
                with tarfile.open(fileobj=stream, mode="w|") as archive:
                    for index, source in enumerate(inputs):
                        export_tree(archive, source, str(index))
                stream.flush()
                connection.shutdown(socket.SHUT_WR)
                response = read_header(stream)
                if response.get("status") == "timeout":
                    raise subprocess.TimeoutExpired(command, timeout)
                if response.get("status") != "ok":
                    raise RuntimeError("isolated worker failed: " + str(response.get("error", "invalid response")))
                extract_tree(stream, output_dir, allowed_roots={"outputs"})
        # Keep caller paths simple, without exposing transport framing.
        root = output_dir / "outputs"
        if not root.is_dir():
            raise RuntimeError("worker output archive is missing its root")
        for path in root.iterdir():
            path.rename(output_dir / path.name)
        root.rmdir()
        return subprocess.CompletedProcess(command, int(response["returncode"]),
                                           response.get("stdout", ""), response.get("stderr", ""))
    except (OSError, ValueError, tarfile.TarError) as error:
        raise RuntimeError("isolated worker transport unavailable: " + str(error)) from error

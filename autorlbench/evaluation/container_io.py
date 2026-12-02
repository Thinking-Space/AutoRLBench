"""Copy stopped Docker container data without sharing candidate-owned host files."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
import os
import re
import stat
import subprocess
import tarfile
import tempfile
import threading
import time

from ..runtimes.isolated_worker import extract_tree


IMPORT_TIMEOUT_S = 1800


def _link_target(target, relative):
    link = PurePosixPath(target)
    if link.is_absolute():
        if ".." in link.parts or not any(link.is_relative_to(root) for root in ("/workspace", "/autorlbench/prepared")):
            raise RuntimeError("runtime input symlink escapes public inputs")
    else:
        depth = len(relative.parent.parts)
        for part in link.parts:
            if part == "..":
                depth -= 1
                if depth < 0:
                    raise RuntimeError("runtime input symlink escapes its export")
            elif part != ".":
                depth += 1


def _runtime_archive(archive, source, target):
    """Export through directory descriptors; never follow a submitted link."""
    source = Path(source)
    if source.is_symlink():
        raise RuntimeError("runtime input root must be a real directory")
    root_fd = os.open(source, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)

    def visit(parent_fd, filename, relative):
        info = os.stat(filename, dir_fd=parent_fd, follow_symlinks=False)
        member = tarfile.TarInfo(str(PurePosixPath(target) / relative))
        member.uid = member.gid = 0
        member.uname = member.gname = ""
        member.mtime = 946684800
        member.mode = stat.S_IMODE(info.st_mode) & 0o777
        if stat.S_ISLNK(info.st_mode):
            link = os.readlink(filename, dir_fd=parent_fd)
            _link_target(link, relative)
            member.type = tarfile.SYMTYPE
            member.linkname = link
            archive.addfile(member)
        elif stat.S_ISDIR(info.st_mode):
            directory = os.open(filename, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
            try:
                member.type = tarfile.DIRTYPE
                member.mode |= 0o700
                archive.addfile(member)
                for child in sorted(os.listdir(directory)):
                    visit(directory, child, relative / child)
            finally:
                os.close(directory)
        elif stat.S_ISREG(info.st_mode):
            descriptor = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
            with os.fdopen(descriptor, "rb") as handle:
                current = os.fstat(handle.fileno())
                if not stat.S_ISREG(current.st_mode) or current.st_nlink != 1:
                    raise RuntimeError("runtime input must be an unshared regular file")
                member.mode = (stat.S_IMODE(current.st_mode) & 0o777) | 0o600
                member.size = current.st_size
                archive.addfile(member, handle)
        else:
            raise RuntimeError("special file in runtime inputs")

    try:
        visit(root_fd, ".", PurePosixPath("."))
    finally:
        os.close(root_fd)


def import_runtime_inputs(name, inputs: dict[Path, str], *, staging_root, cancelled=None):
    """Stream public runtime trees into a created, unstarted container.

    Inputs have already passed validate_export(links=True). Preserve safe
    workspace/prepared links rather than dereferencing model caches; write no
    host-owned bind mounts and grant no candidate process access to this pipe.
    """
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("invalid runtime container name")
    if not isinstance(staging_root, str) or not re.fullmatch(r"/autorlbench-inputs-[0-9a-f]{32}", staging_root):
        raise ValueError("runtime inputs require a fresh opaque staging root")
    prefix = staging_root.removeprefix("/")
    allowed = {"/workspace": "workspace", "/autorlbench/prepared": "autorlbench/prepared"}
    if not isinstance(inputs, dict) or not inputs or any(target not in allowed for target in inputs.values()):
        raise ValueError("runtime inputs require fixed workspace/prepared destinations")
    if len(set(inputs.values())) != len(inputs):
        raise ValueError("duplicate runtime input destination")
    cancelled = cancelled if cancelled is not None else threading.Event()
    if cancelled.is_set():
        raise RuntimeError("runtime input transfer was cancelled")
    with tempfile.TemporaryFile() as stderr:
        process = subprocess.Popen(["docker", "cp", "-", name + ":/"], stdin=subprocess.PIPE,
                                   stdout=subprocess.DEVNULL, stderr=stderr)
        finished = threading.Event()
        reason = []
        deadline = time.monotonic() + IMPORT_TIMEOUT_S

        def watchdog():
            while not finished.wait(0.1):
                if cancelled.is_set() or time.monotonic() > deadline:
                    reason.append("cancelled" if cancelled.is_set() else "timed out")
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                    return

        watcher = threading.Thread(target=watchdog, daemon=True)
        watcher.start()
        try:
            try:
                with tarfile.open(fileobj=process.stdin, mode="w|", format=tarfile.PAX_FORMAT) as archive:
                    staging = tarfile.TarInfo(prefix)
                    staging.type, staging.mode, staging.mtime = tarfile.DIRTYPE, 0o755, 946684800
                    archive.addfile(staging)
                    if "/autorlbench/prepared" in inputs.values():
                        parent = tarfile.TarInfo(prefix + "/autorlbench")
                        parent.type, parent.mode, parent.mtime = tarfile.DIRTYPE, 0o755, 946684800
                        archive.addfile(parent)
                    for source, target in inputs.items():
                        if cancelled.is_set():
                            raise RuntimeError("runtime input transfer was cancelled")
                        _runtime_archive(archive, source, prefix + "/" + allowed[target])
                process.stdin.close()
                process.wait(timeout=max(1, deadline - time.monotonic()))
            except (OSError, tarfile.TarError, RuntimeError, subprocess.TimeoutExpired) as error:
                if reason or cancelled.is_set():
                    raise RuntimeError("runtime input transfer " + (reason[0] if reason else "cancelled")) from error
                raise RuntimeError("runtime input transfer failed") from error
            if reason or cancelled.is_set():
                raise RuntimeError("runtime input transfer " + (reason[0] if reason else "cancelled"))
            if process.returncode:
                raise RuntimeError("Docker rejected runtime input transfer")
        finally:
            finished.set()
            if process.poll() is None:
                process.kill()
            # Killing the reader releases any blocked stdin writer/flush.
            try:
                process.stdin.close()
            except OSError:
                pass
            process.wait(timeout=30)
            watcher.join(timeout=5)


def export_container_tree(name, source, destination, *, cancelled=None):
    """Safely stream a stopped container's outputs as the Docker client UID.

    Only the daemon reads the container's private layer. The safe extractor
    creates host-owned files and rejects links, devices and path traversal;
    mode-000 root-owned outputs never become host-owned cleanup obstacles.
    """
    path = PurePosixPath(source)
    if not path.is_absolute() or ".." in path.parts or not path.name:
        raise ValueError("container export requires a fixed absolute source")
    cancelled = cancelled if cancelled is not None else threading.Event()
    destination = Path(destination)
    if not destination.is_dir() or destination.is_symlink() or any(destination.iterdir()):
        raise ValueError("container export requires an empty real destination")
    with tempfile.TemporaryFile() as stderr:
        process = subprocess.Popen(["docker", "cp", name + ":" + str(path), "-"],
                                   stdout=subprocess.PIPE, stderr=stderr)
        finished = threading.Event()
        reason = []
        deadline = time.monotonic() + 300

        def watchdog():
            while not finished.wait(0.1):
                if cancelled.is_set() or time.monotonic() > deadline:
                    reason.append("cancelled" if cancelled.is_set() else "timed out")
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                    return

        watcher = threading.Thread(target=watchdog, daemon=True)
        watcher.start()
        try:
            if cancelled.is_set():
                raise RuntimeError("container output collection was cancelled")
            try:
                extract_tree(process.stdout, destination, allowed_roots={path.name})
            except (OSError, tarfile.TarError, RuntimeError) as error:
                if reason:
                    raise RuntimeError("container output collection " + reason[0]) from error
                raise
            process.wait(timeout=30)
            if reason or cancelled.is_set():
                raise RuntimeError("container output collection " + (reason[0] if reason else "cancelled"))
            if process.returncode:
                stderr.seek(0)
                raise RuntimeError("cannot collect stopped container outputs: "
                                   + stderr.read(4096).decode(errors="replace"))
            root = destination / path.name
            if not root.is_dir():
                raise RuntimeError("container output archive is missing its root")
            return root
        finally:
            finished.set()
            if process.poll() is None:
                process.kill()
            process.wait(timeout=30)
            process.stdout.close()
            watcher.join(timeout=5)

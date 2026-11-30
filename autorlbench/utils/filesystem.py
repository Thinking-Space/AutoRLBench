from __future__ import annotations

import hashlib
import os
import shutil
import stat
import uuid
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence


def pick_existing(root: Path, candidates: Sequence[str]) -> Optional[Path]:
    """Return the first existing file among the candidate names."""
    for relative_path in candidates:
        path = root / relative_path
        if path.exists():
            return path
    return None


def ensure_dir(path: Path) -> Path:
    """Create the directory and return the path, for use inside expressions."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def copy_tree(src: Path, dst: Path, ignore: Optional[Iterable[str]] = None) -> Path:
    """Copy a directory tree; if the destination exists, clear it first so the result is deterministic.

    Copies with symlinks=True, preserving symlinks as-is (including dangling ones), matching
    link_tree below.
    """
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns(*(ignore or [])))
    return dst


def link_tree(src: Path, dst: Path) -> Path:
    """Copy a directory tree with hard links, falling back to a regular copy across filesystems.

    For staging a directory whose contents are large or read-only but whose original path must not
    be exposed: a bind mount shows its source in /proc/mounts, and repo paths carry the task id.
    Unlike copy_tree, an existing destination is an error -- staging sites always write into a
    fresh run directory, and silently reusing a stale copy would hide that.
    """

    def link_or_copy(source: str, destination: str) -> None:
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)

    shutil.copytree(src, dst, symlinks=True, copy_function=link_or_copy)
    return dst


def iter_files(root: Path, ignore_dirs: Optional[Iterable[str]] = None) -> Iterator[Path]:
    """Iterate over files in a directory, optionally skipping generated directories."""
    ignored = set(ignore_dirs or [])
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name not in ignored]
        for filename in filenames:
            yield Path(dirpath) / filename


def tree_digest(root: Path, ignore_dirs: Optional[Iterable[str]] = None) -> str:
    """Hash relative paths together with file contents, for change detection and cache keys."""
    digest = hashlib.sha256()
    for path in sorted(iter_files(root, ignore_dirs=ignore_dirs)):
        relative_path = path.resolve().relative_to(root.resolve())
        digest.update(str(relative_path).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(path.stat().st_size).encode("utf-8"))
        digest.update(b"\0")
        with open(path, "rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def untrusted_tree_digest(
    root: Path, *, trusted_parent: Path, max_bytes: int = 64 << 30, max_entries: int = 1_000_000,
) -> str:
    """Hash a collected tree without following links or opening special files.

    ``trusted_parent`` is the host-owned trial directory. Every component below
    it is opened relative to a pinned directory fd with O_NOFOLLOW. Symlinks are
    represented by their target text, never dereferenced. Multiply linked files
    are rejected because their other names may be outside the collected tree.
    The limits bound deliberately huge/sparse artifacts; callers must fail the
    result closed if this function raises. Ordinary-file hashes retain the
    historical ``tree_digest`` encoding.
    """
    root, trusted_parent = Path(root).absolute(), Path(trusted_parent).absolute()
    relative = root.relative_to(trusted_parent)
    if ".." in relative.parts:
        raise ValueError("artifact root escapes its trusted parent")
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(trusted_parent, directory_flags)
    entries = []
    total = 0
    seen = 0
    digest = hashlib.sha256()

    def inspect(directory, prefix):
        nonlocal seen
        if len(prefix.parts) > 128:
            raise ValueError("artifact exceeds the directory depth limit")
        before = os.fstat(directory)
        for name in sorted(os.listdir(directory)):
            seen += 1
            if seen > max_entries:
                raise ValueError("artifact exceeds the entry limit")
            item = prefix / name
            metadata = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if stat.S_ISDIR(metadata.st_mode):
                child = os.open(name, directory_flags, dir_fd=directory)
                try:
                    if os.fstat(child).st_ino != metadata.st_ino:
                        raise ValueError("artifact directory changed during inspection")
                    inspect(child, item)
                finally:
                    os.close(child)
            elif stat.S_ISLNK(metadata.st_mode):
                entries.append((item, metadata, os.readlink(name, dir_fd=directory)))
            elif stat.S_ISREG(metadata.st_mode):
                if metadata.st_nlink != 1:
                    raise ValueError("artifact contains a multiply linked file")
                entries.append((item, metadata, None))
            else:
                raise ValueError("artifact contains a special file")
        after = os.fstat(directory)
        if (before.st_mtime_ns, before.st_ctime_ns) != (after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError("artifact directory changed during inspection")

    try:
        for part in relative.parts:
            child = os.open(part, directory_flags, dir_fd=fd)
            os.close(fd)
            fd = child
        inspect(fd, Path())
        for item, metadata, link_target in sorted(entries, key=lambda row: row[0]):
            digest.update(os.fsencode(item))
            digest.update(b"\0")
            if link_target is not None:
                digest.update(b"symlink\0" + os.fsencode(link_target) + b"\0")
                continue
            total += metadata.st_size
            if total > max_bytes:
                raise ValueError("artifact exceeds the byte limit")
            parent = os.dup(fd)
            try:
                for part in item.parts[:-1]:
                    child = os.open(part, directory_flags, dir_fd=parent)
                    os.close(parent)
                    parent = child
                file_fd = os.open(item.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                                  dir_fd=parent)
            finally:
                os.close(parent)
            with os.fdopen(file_fd, "rb") as handle:
                opened = os.fstat(handle.fileno())
                identity = lambda value: (value.st_dev, value.st_ino, value.st_mode, value.st_nlink,
                                          value.st_size, value.st_mtime_ns, value.st_ctime_ns)
                if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or identity(opened) != identity(metadata):
                    raise ValueError("artifact file changed during inspection")
                digest.update(str(opened.st_size).encode("ascii") + b"\0")
                remaining = opened.st_size
                while remaining:
                    chunk = handle.read(min(1 << 20, remaining))
                    if not chunk:
                        raise ValueError("artifact file shrank during inspection")
                    digest.update(chunk)
                    remaining -= len(chunk)
                if identity(os.fstat(handle.fileno())) != identity(opened):
                    raise ValueError("artifact file changed while hashing")
            digest.update(b"\0")
        return digest.hexdigest()
    finally:
        os.close(fd)


def read_untrusted_file(path: Path, *, trusted_parent: Path, max_bytes: int = 16 << 20) -> bytes:
    """Read a bounded regular artifact through pinned, non-symlink parents."""
    relative = Path(path).absolute().relative_to(Path(trusted_parent).absolute())
    if not relative.parts or ".." in relative.parts:
        raise ValueError("invalid artifact path")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    parent = os.open(trusted_parent, flags)
    try:
        for part in relative.parts[:-1]:
            child = os.open(part, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        metadata = os.stat(relative.name, dir_fd=parent, follow_symlinks=False)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise ValueError("artifact must be a singly linked regular file")
        if metadata.st_size > max_bytes:
            raise ValueError("artifact exceeds the byte limit")
        fd = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                     dir_fd=parent)
    finally:
        os.close(parent)
    with os.fdopen(fd, "rb") as handle:
        identity = lambda value: (value.st_dev, value.st_ino, value.st_mode, value.st_nlink,
                                  value.st_size, value.st_mtime_ns, value.st_ctime_ns)
        before = os.fstat(handle.fileno())
        if identity(before) != identity(metadata) or not stat.S_ISREG(before.st_mode):
            raise ValueError("artifact changed before reading")
        payload = handle.read(metadata.st_size + 1)
        if len(payload) != metadata.st_size or identity(before) != identity(os.fstat(handle.fileno())):
            raise ValueError("artifact changed while reading")
        return payload


def write_artifact_text(path: Path, text: str, *, trusted_parent: Path) -> None:
    """Replace an artifact atomically without following existing files or parents."""
    relative = Path(path).absolute().relative_to(Path(trusted_parent).absolute())
    if not relative.parts or ".." in relative.parts:
        raise ValueError("invalid artifact path")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    parent = os.open(trusted_parent, flags)
    temporary = None
    try:
        for part in relative.parts[:-1]:
            child = os.open(part, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        temporary = f".autorlbench-{uuid.uuid4().hex}.tmp"
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                     0o600, dir_fd=parent)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, relative.name, src_dir_fd=parent, dst_dir_fd=parent)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary, dir_fd=parent)
        os.close(parent)


def write_text(path: Path, text: str) -> Path:
    """Write UTF-8 text, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)
    return path

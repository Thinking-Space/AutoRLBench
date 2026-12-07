from __future__ import annotations

import json
import multiprocessing
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from desktop_env import pydeps_bundle


def _ensure_in_subprocess(start_event, result_queue) -> None:
    start_event.wait()
    try:
        result_queue.put(("ok", str(pydeps_bundle.ensure_python_deps_tarball())))
    except Exception as exc:
        result_queue.put(("error", repr(exc)))


@pytest.fixture
def lightweight_bundle(monkeypatch, tmp_path):
    source = tmp_path / "payload.txt"
    source.write_text("payload", encoding="utf-8")
    manifest = {
        "bundle_version": pydeps_bundle.PYDEPS_BUNDLE_VERSION,
        "distributions": {"demo-package": "1.0"},
    }
    monkeypatch.setenv("GPT54_HYBRID_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(
        pydeps_bundle,
        "_collect_entries",
        lambda: (
            [("payload.txt", source)],
            manifest["distributions"],
            {pydeps_bundle.PYDEPS_MANIFEST, "payload.txt"},
        ),
    )
    return manifest


def test_concurrent_warm_hits_do_not_lock_or_scan_gzip(
    monkeypatch, lightweight_bundle
) -> None:
    tarball = pydeps_bundle.ensure_python_deps_tarball()

    def unexpected_lock(*args, **kwargs):
        raise AssertionError("warm cache hit constructed a FileLock")

    def unexpected_tar_open(*args, **kwargs):
        raise AssertionError("warm cache hit opened the gzip tarball")

    monkeypatch.setattr(pydeps_bundle, "FileLock", unexpected_lock)
    monkeypatch.setattr(pydeps_bundle.tarfile, "open", unexpected_tar_open)

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(
            executor.map(
                lambda _: pydeps_bundle.ensure_python_deps_tarball(), range(8)
            )
        )

    assert results == [tarball] * 8


def test_concurrent_cold_miss_builds_once(monkeypatch, lightweight_bundle) -> None:
    real_file_lock = pydeps_bundle.FileLock
    real_tar_open = pydeps_bundle.tarfile.open
    count_lock = threading.Lock()
    lock_paths = []
    build_count = 0

    def recording_file_lock(path, *args, **kwargs):
        with count_lock:
            lock_paths.append(path)
        return real_file_lock(path, *args, **kwargs)

    def counting_tar_open(*args, **kwargs):
        nonlocal build_count
        mode = args[1] if len(args) > 1 else kwargs.get("mode", "r")
        if mode == "w:gz":
            with count_lock:
                build_count += 1
            time.sleep(0.05)
        return real_tar_open(*args, **kwargs)

    monkeypatch.setattr(pydeps_bundle, "FileLock", recording_file_lock)
    monkeypatch.setattr(pydeps_bundle.tarfile, "open", counting_tar_open)

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(
            executor.map(
                lambda _: pydeps_bundle.ensure_python_deps_tarball(), range(8)
            )
        )

    assert build_count == 1
    assert len(set(results)) == 1
    assert results[0].is_file()
    assert pydeps_bundle._ready_sidecar_matches(results[0], lightweight_bundle)
    digest = (
        results[0]
        .name.removeprefix(f"pydeps-v{pydeps_bundle.PYDEPS_BUNDLE_VERSION}-")
        .removesuffix(".tar.gz")
    )
    assert {Path(path).name for path in lock_paths} == {
        f"pydeps-bundle-{digest}.lock"
    }


def test_multiprocess_cold_miss_builds_once(monkeypatch, lightweight_bundle) -> None:
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("test relies on fork inheriting the lightweight bundle fixture")

    context = multiprocessing.get_context("fork")
    build_count = context.Value("i", 0)
    real_tar_open = pydeps_bundle.tarfile.open

    def counting_tar_open(*args, **kwargs):
        mode = args[1] if len(args) > 1 else kwargs.get("mode", "r")
        if mode == "w:gz":
            with build_count.get_lock():
                build_count.value += 1
            time.sleep(0.05)
        return real_tar_open(*args, **kwargs)

    monkeypatch.setattr(pydeps_bundle.tarfile, "open", counting_tar_open)
    start_event = context.Event()
    result_queue = context.Queue()
    processes = [
        context.Process(target=_ensure_in_subprocess, args=(start_event, result_queue))
        for _ in range(4)
    ]
    for process in processes:
        process.start()
    start_event.set()
    try:
        for process in processes:
            process.join(timeout=10)
        assert all(not process.is_alive() for process in processes)
        assert all(process.exitcode == 0 for process in processes)
        results = [result_queue.get(timeout=2) for _ in processes]
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
        result_queue.close()

    assert build_count.value == 1
    assert {status for status, _ in results} == {"ok"}
    assert len({path for _, path in results}) == 1


@pytest.mark.parametrize(
    "sidecar_contents",
    [
        "not-json",
        json.dumps(
            {
                "ready_version": pydeps_bundle.PYDEPS_READY_VERSION,
                "manifest": {"bundle_version": -1, "distributions": {}},
                "tarball": "wrong.tar.gz",
                "size": 1,
            }
        ),
    ],
)
def test_invalid_or_mismatched_sidecar_is_repaired_without_rebuild(
    monkeypatch, lightweight_bundle, sidecar_contents
) -> None:
    tarball = pydeps_bundle.ensure_python_deps_tarball()
    original_bytes = tarball.read_bytes()
    pydeps_bundle._ready_sidecar_path(tarball).write_text(
        sidecar_contents, encoding="utf-8"
    )

    real_file_lock = pydeps_bundle.FileLock
    real_tar_open = pydeps_bundle.tarfile.open
    lock_count = 0
    read_count = 0
    write_count = 0

    def counting_file_lock(*args, **kwargs):
        nonlocal lock_count
        lock_count += 1
        return real_file_lock(*args, **kwargs)

    def counting_tar_open(*args, **kwargs):
        nonlocal read_count, write_count
        mode = args[1] if len(args) > 1 else kwargs.get("mode", "r")
        if mode == "r:gz":
            read_count += 1
        elif mode == "w:gz":
            write_count += 1
        return real_tar_open(*args, **kwargs)

    monkeypatch.setattr(pydeps_bundle, "FileLock", counting_file_lock)
    monkeypatch.setattr(pydeps_bundle.tarfile, "open", counting_tar_open)

    assert pydeps_bundle.ensure_python_deps_tarball() == tarball
    assert lock_count == 1
    assert read_count == 1
    assert write_count == 0
    assert tarball.read_bytes() == original_bytes
    assert pydeps_bundle._ready_sidecar_matches(tarball, lightweight_bundle)


def test_same_size_corruption_invalidates_sidecar_and_rebuilds(
    monkeypatch, lightweight_bundle
) -> None:
    tarball = pydeps_bundle.ensure_python_deps_tarball()
    original_stat = tarball.stat()
    time.sleep(0.01)
    with tarball.open("r+b") as handle:
        first_byte = handle.read(1)
        handle.seek(0)
        handle.write(b"X" if first_byte != b"X" else b"Y")
        handle.flush()
        os.fsync(handle.fileno())

    corrupted_stat = tarball.stat()
    assert corrupted_stat.st_size == original_stat.st_size
    assert (
        corrupted_stat.st_mtime_ns != original_stat.st_mtime_ns
        or corrupted_stat.st_ctime_ns != original_stat.st_ctime_ns
    )
    assert not pydeps_bundle._ready_sidecar_matches(tarball, lightweight_bundle)

    real_file_lock = pydeps_bundle.FileLock
    real_tar_open = pydeps_bundle.tarfile.open
    lock_count = 0
    read_count = 0
    write_count = 0

    def counting_file_lock(*args, **kwargs):
        nonlocal lock_count
        lock_count += 1
        return real_file_lock(*args, **kwargs)

    def counting_tar_open(*args, **kwargs):
        nonlocal read_count, write_count
        mode = args[1] if len(args) > 1 else kwargs.get("mode", "r")
        if mode == "r:gz":
            read_count += 1
        elif mode == "w:gz":
            write_count += 1
        return real_tar_open(*args, **kwargs)

    monkeypatch.setattr(pydeps_bundle, "FileLock", counting_file_lock)
    monkeypatch.setattr(pydeps_bundle.tarfile, "open", counting_tar_open)

    assert pydeps_bundle.ensure_python_deps_tarball() == tarball
    assert lock_count == 1
    assert read_count == 1
    assert write_count == 1
    assert pydeps_bundle._ready_sidecar_matches(tarball, lightweight_bundle)


def test_symlink_cache_entries_are_not_warm_hits(lightweight_bundle) -> None:
    tarball = pydeps_bundle.ensure_python_deps_tarball()
    sidecar = pydeps_bundle._ready_sidecar_path(tarball)

    saved_sidecar = sidecar.with_name("saved-ready.json")
    sidecar.replace(saved_sidecar)
    sidecar.symlink_to(saved_sidecar.name)
    assert not pydeps_bundle._ready_sidecar_matches(tarball, lightweight_bundle)

    assert pydeps_bundle.ensure_python_deps_tarball() == tarball
    assert not sidecar.is_symlink()

    saved_tarball = tarball.with_name("saved-tarball.tar.gz")
    tarball.replace(saved_tarball)
    tarball.symlink_to(saved_tarball.name)
    assert not pydeps_bundle._ready_sidecar_matches(tarball, lightweight_bundle)

    assert pydeps_bundle.ensure_python_deps_tarball() == tarball
    assert not tarball.is_symlink()
    assert pydeps_bundle._ready_sidecar_matches(tarball, lightweight_bundle)


def test_legacy_tarball_without_sidecar_is_validated_once(
    monkeypatch, lightweight_bundle
) -> None:
    tarball = pydeps_bundle.ensure_python_deps_tarball()
    sidecar = pydeps_bundle._ready_sidecar_path(tarball)
    sidecar.unlink()

    real_tar_open = pydeps_bundle.tarfile.open
    read_count = 0

    def counting_tar_open(*args, **kwargs):
        nonlocal read_count
        mode = args[1] if len(args) > 1 else kwargs.get("mode", "r")
        if mode == "r:gz":
            read_count += 1
        return real_tar_open(*args, **kwargs)

    monkeypatch.setattr(pydeps_bundle.tarfile, "open", counting_tar_open)

    assert pydeps_bundle.ensure_python_deps_tarball() == tarball
    assert read_count == 1
    assert sidecar.is_file()

    assert pydeps_bundle.ensure_python_deps_tarball() == tarball
    assert read_count == 1

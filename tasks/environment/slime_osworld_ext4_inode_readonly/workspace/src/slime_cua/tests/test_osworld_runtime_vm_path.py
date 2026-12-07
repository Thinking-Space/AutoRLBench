from __future__ import annotations

from pathlib import Path

import pytest

from slime_cua.polar.osworld_runtime import (
    _resolve_osworld_repo,
    _validate_docker_vm_path,
)


def test_validate_docker_vm_path_accepts_regular_file(tmp_path: Path) -> None:
    image = tmp_path / "Ubuntu.qcow2"
    image.write_bytes(b"QFI\xfb" + b"\0" * 64)

    assert _validate_docker_vm_path(image) == str(image)


def test_validate_docker_vm_path_rejects_missing_path(tmp_path: Path) -> None:
    image = tmp_path / "missing.qcow2"

    with pytest.raises(FileNotFoundError, match="refusing a Docker bind mount"):
        _validate_docker_vm_path(image)

    assert not image.exists()


def test_validate_docker_vm_path_rejects_directory(tmp_path: Path) -> None:
    image = tmp_path / "Ubuntu.qcow2"
    image.mkdir()

    with pytest.raises(ValueError, match="must be a regular file"):
        _validate_docker_vm_path(image)


def test_validate_docker_vm_path_rejects_non_qcow2_file(tmp_path: Path) -> None:
    image = tmp_path / "Ubuntu.qcow2"
    image.write_bytes(b"not-a-qcow2-image")

    with pytest.raises(ValueError, match="not a qcow2 file"):
        _validate_docker_vm_path(image)


def test_validate_docker_vm_path_preserves_implicit_download() -> None:
    assert _validate_docker_vm_path(None) is None
    assert _validate_docker_vm_path("") is None


def test_resolve_osworld_repo_rejects_invalid_explicit_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Configured OSWorld checkout"):
        _resolve_osworld_repo(tmp_path / "old-roll-cpu-layout")


def test_resolve_osworld_repo_accepts_explicit_checkout(tmp_path: Path) -> None:
    repo = tmp_path / "Custom-OSWorld-Verified"
    desktop_env = repo / "desktop_env"
    desktop_env.mkdir(parents=True)
    (desktop_env / "desktop_env.py").write_text("# test\n", encoding="utf-8")

    assert _resolve_osworld_repo(repo) == repo.resolve()

import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]
MODEL_STORE = ROOT / "scripts/polar/ov2_model_store.py"


def write_release(path, files):
    path.mkdir(parents=True)
    manifest = []
    for name, data in files.items():
        (path / name).write_bytes(data)
        manifest.append(
            {
                "path": name,
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    (path / "model_manifest.json").write_text(json.dumps({"files": manifest}))


def test_inventory_workers_unique():
    out = subprocess.check_output(
        [sys.executable, "scripts/polar/ov2_multihost.py", "workers"],
        cwd=ROOT,
        text=True,
    ).split()
    assert len(out) == 4
    assert len(set(out)) == 4
    assert all(worker.endswith(":30001") for worker in out)


def test_model_activate_verify_and_gc(tmp_path):
    root = tmp_path / "models"
    for name in ("v1", "v2"):
        write_release(root / name, {"x": b"model"})
    subprocess.check_call(
        [
            sys.executable,
            str(MODEL_STORE),
            "activate",
            "--root",
            str(root),
            "--version",
            "v2",
        ]
    )
    subprocess.check_call(
        [
            sys.executable,
            str(MODEL_STORE),
            "gc",
            "--root",
            str(root),
            "--keep",
            "0",
            "--execute",
        ]
    )
    assert (root / "current").is_symlink()
    assert (root / "current").resolve() == (root / "v2").resolve()
    assert (root / "v2").is_dir()
    assert not (root / "v1").exists()


def test_model_verify_checks_each_payload_size_and_hash(tmp_path):
    release = tmp_path / "release"
    write_release(release, {"a": b"first", "b": b"second"})
    subprocess.check_call([sys.executable, str(MODEL_STORE), "verify", str(release)])

    (release / "b").write_bytes(b"changed!")
    result = subprocess.run(
        [sys.executable, str(MODEL_STORE), "verify", str(release)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    assert f"size mismatch: {release / 'b'}" in result.stderr

    (release / "b").write_bytes(b"tamper")
    result = subprocess.run(
        [sys.executable, str(MODEL_STORE), "verify", str(release)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    assert f"sha256 mismatch: {release / 'b'}" in result.stderr

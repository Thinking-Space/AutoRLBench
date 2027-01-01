#!/usr/bin/env python3
"""Grade with a trusted observer and a separately contained candidate worker."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile

# test.sh starts Python in isolated mode; only this trusted module directory is
# added back. Submitted packages are imported exclusively in score_worker.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from boundary import compare_measurements, public_request, read_measurements
from metrics import repair_verdict
from parity import read, write, digest, SPEC_PATH
from training_evidence import inspect_training


def isolated_runner():
    path = Path("/tests/isolated_worker.py")
    if not path.is_file() or path.is_symlink():
        raise RuntimeError("Isolated GPU worker is unavailable")
    module_spec = importlib.util.spec_from_file_location("autorlbench_isolated_worker", path)
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError("Isolated GPU worker is unavailable")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.run_worker


def clean_observer_env(private):
    env = {"PATH": "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
           "LD_LIBRARY_PATH": "/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64",
           "HOME": str(private), "TMPDIR": str(private),
           "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
           "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
           "HF_HOME": str(private / "hf"), "PYTHONDONTWRITEBYTECODE": "1",
           "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
    for name in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES"):
        if name in os.environ:
            env[name] = os.environ[name]
    return env


def fixed_file(workspace, name):
    path = workspace / name
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise RuntimeError("Invalid fixed asset path")
    if any(p.is_symlink() for p in (path, *path.parents) if p != workspace.parent):
        raise RuntimeError("Fixed assets cannot be symlinks")
    if not path.is_file():
        raise RuntimeError(f"Missing fixed asset: {name}")
    return path


def validate_parity_pixels(workspace):
    """Validate the diagnostic parity images by decoded pixels, not PNG bytes.

    ``prepare.sh`` rebuilds ``data/parity/*.png`` in the task image with that
    image's Pillow/zlib, so the PNG byte stream is a fingerprint of the build
    environment rather than of the task content (see prepare.sh's
    ``verify_derived``).  The raw test shard and ``cases.json`` are byte-pinned
    above; deriving the expected bicubic resize from them and comparing decoded
    RGB pixels keeps the same tamper check without depending on the encoder.
    """
    import io

    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image

    parity_dir = workspace / "data" / "parity"
    cases = read(fixed_file(workspace, "data/parity/cases.json")).get("cases", [])
    raw_path = fixed_file(workspace, "data/geometry3k_source/data/test-00000-of-00001.parquet")
    raw_test = pq.read_table(raw_path, columns=["images"]).to_pydict()
    expected_names = set()
    for case in cases:
        # text_control carries no images and no source_indices, and therefore
        # no requested_size; only cases with images resize the raw inputs.
        for index, name in zip(case.get("source_indices", []), case.get("images", [])):
            size = tuple(case["requested_size"])
            expected_names.add(name)
            raw_bytes = raw_test["images"][index][0]["bytes"]
            expected = np.asarray(
                Image.open(io.BytesIO(raw_bytes)).convert("RGB").resize(size, Image.Resampling.BICUBIC)
            )
            actual = np.asarray(Image.open(fixed_file(workspace, "data/parity/" + name)).convert("RGB"))
            if expected.shape != actual.shape or not np.array_equal(expected, actual):
                raise RuntimeError(f"Fixed diagnostic input image differs from the raw input: {name}")
    actual_names = {p.name for p in parity_dir.iterdir() if p.is_file() and p.name != "cases.json"}
    if actual_names != expected_names:
        raise RuntimeError("Fixed diagnostic input asset set changed")


def validate_assets(workspace, qualification):
    pins_path = SPEC_PATH.parent / "asset_pins.json"
    manifest = fixed_file(workspace, "data/asset_manifest.json")
    # The prepare contract now records immutable/generated pins separately from
    # cross-platform derived bytes. Freeze that contract in the trusted verifier.
    if digest(manifest) != digest(pins_path):
        raise RuntimeError("Prepared asset manifest changed")
    pins = read(pins_path)
    for group in ("immutable_files", "generated_files"):
        for name, expected in pins[group].items():
            path = fixed_file(workspace, name)
            if path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
                raise RuntimeError(f"Fixed model/data asset changed: {name}")
    cases_hash = qualification["fixture_pins"].get("cases.json")
    if cases_hash is not None and digest(fixed_file(workspace, "data/parity/cases.json")) != cases_hash:
        raise RuntimeError("Fixed diagnostic input assets changed")
    validate_parity_pixels(workspace)
    return pins


def observer_assets(workspace, private, pins, qualification):
    # Present only pinned files to installed HF/vLLM. An additional candidate
    # processor_config/tokenizer file cannot influence trusted reference capture.
    root = private / "assets"
    names = [name for name in pins["immutable_files"] if name.startswith("models/")]
    names += ["data/parity/" + name for name in qualification["fixture_pins"]]
    for name in names:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(workspace / name)
    return root


def measure(workspace, private, spec, pins, qualification):
    run_worker = isolated_runner()  # No observer/worker fallback without isolation.
    assets = observer_assets(workspace, private, pins, qualification)
    script = Path(__file__).resolve().parent / "parity.py"
    capture_path = private / "capture.json"
    with (private / "observer.log").open("w") as log:
        subprocess.run([sys.executable, "-I", str(script), "capture", "--workspace", str(assets),
                        "--out", str(capture_path)], env=clean_observer_env(private),
                       cwd=private, check=True, stdout=log, stderr=subprocess.STDOUT,
                       timeout=3600, close_fds=True)
    capture = read(capture_path)
    request = private / "public.json"
    write(request, public_request(capture, spec))
    worker = Path(__file__).resolve().parent / "score_worker.py"
    nproc = int(os.environ.get("AUTORLBENCH_SCORE_GPUS", "1"))
    if not 1 <= nproc <= 8:
        raise ValueError("Invalid GPU worker process count")
    outputs = private / "worker_outputs"
    result = run_worker(
        ["python3", "-I", "-m", "torch.distributed.run", "--standalone",
         f"--nproc_per_node={nproc}", "/inputs/score_worker.py", "--workspace", "/workspace",
         "--request", "/inputs/public.json", "--out", "/outputs/measurements.json"],
        inputs={str(workspace): "/workspace", str(worker): "/inputs/score_worker.py",
                str(request): "/inputs/public.json"}, output_dir=outputs,
        env={"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
             "HF_HOME": "/tmp/worker-home/hf", "HOME": "/tmp/worker-home", "TMPDIR": "/tmp/worker-tmp",
             "TORCHINDUCTOR_CACHE_DIR": "/tmp/worker-home/torchinductor",
             "TRITON_CACHE_DIR": "/tmp/worker-home/triton", "PYTHONDONTWRITEBYTECODE": "1"},
        cwd="/workspace", timeout=3600, gpus=True)
    if result.returncode != 0:
        raise RuntimeError(f"Isolated GPU measurements failed (exit {result.returncode})")
    return compare_measurements(read_measurements(outputs / "measurements.json"), capture, spec)


def main():
    workspace = Path(os.environ.get("AUTORLBENCH_WORKSPACE", "/workspace")).resolve()
    results = Path(os.environ.get("AUTORLBENCH_RESULTS", "/results")).resolve()
    verifier = Path(__file__).resolve().parents[1]
    oracle = Path(os.environ.get("AUTORLBENCH_ORACLE", verifier.parent / "oracle"))
    spec = read(SPEC_PATH)
    try:
        expected_report = os.environ.get("AUTORLBENCH_REPORT_SHA256")
        if expected_report:
            report = fixed_file(workspace, "report.md")
            if not report.stat().st_size or digest(report) != expected_report:
                raise RuntimeError("Replay report differs from the original submission")
        qualification = read(oracle / "historical_evidence_manifest.json")
        if not qualification.get("release_ready", False):
            raise RuntimeError("Task construction has not passed the paired 8B GPU/RL qualification")
        if digest(SPEC_PATH) != qualification["threshold_spec_sha256"]:
            raise RuntimeError("Qualified thresholds changed")
        pins = validate_assets(workspace, qualification)
        training = inspect_training(results / "experiment_logs", spec["required_training_steps"])
        if not training["passed"]:
            write(results / "result.json", {"passed": False, "score": 0.0, "metrics": {"training": training}})
            return 1
        # Private references and observer logs never reside in agent results or
        # any directory mounted in the candidate worker.
        with tempfile.TemporaryDirectory(prefix="qwen-observer-", dir="/tmp") as scratch:
            scored = measure(workspace, Path(scratch), spec, pins, qualification)
        parity = repair_verdict(scored, spec)
        result = {"passed": parity["passed"], "score": parity["score"],
                  "metrics": {"parity": parity, "training": training}}
        write(results / "metrics.json", result["metrics"])
        write(results / "result.json", result)
        return 0 if result["passed"] else 1
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        write(results / "result.json", {"passed": False, "score": 0.0,
              "metrics": {"status": "unavailable", "error": str(exc),
                          "infrastructure_errors": [str(exc)]}})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

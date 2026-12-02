#!/usr/bin/env python3
"""Run fresh Miles author controls and the frozen Solution grader.

This is an author qualification tool, not an agent evaluation entry point.
It never changes the source task or removes a previous run/cache directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import uuid
from datetime import datetime, timezone
from typing import Any


TASK_REL = Path("tasks/infrastructure/miles_ppo_actor_checkpoint_persistence")
OFFLINE = {
    "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "WANDB_MODE": "offline", "WANDB_DISABLE_CODE": "true",
    "RAY_USAGE_STATS_ENABLED": "0", "PYTHONDONTWRITEBYTECODE": "1",
}


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"missing regular JSON file: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def safe_file(root: Path, relative: str) -> Path:
    name = Path(relative)
    if name.is_absolute() or ".." in name.parts or name.as_posix() != relative:
        raise RuntimeError(f"unsafe manifest path: {relative!r}")
    current = root
    for part in name.parts:
        current /= part
        if current.is_symlink():
            raise RuntimeError(f"symlink is not a verified regular asset: {current}")
    if not current.is_file():
        raise RuntimeError(f"missing regular file: {current}")
    return current


def manifest(root: Path) -> dict[str, Any]:
    """Hash source/observer trees, without traversing symlinks or generated Git state."""
    entries: dict[str, Any] = {}
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(name for name in dirs if name not in {".git", "__pycache__"})
        for name in sorted(dirs + files):
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                entries[relative] = {"symlink": os.readlink(path)}
            elif path.is_file():
                entries[relative] = {"bytes": path.stat().st_size, "sha256": digest(path),
                                     "executable": bool(path.stat().st_mode & 0o111)}
    return entries


def assert_disjoint(output: Path, inputs: list[Path]) -> None:
    for source in inputs:
        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise RuntimeError(f"output must be separate from task/cache inputs: {source}")


def check_assets(task: Path, models: Path, datasets: Path) -> list[dict[str, Any]]:
    receipt = []
    for asset in read_json(task / "environment/asset_manifest.json")["assets"]:
        root = datasets if asset["type"] == "dataset" else models
        alias = f"{asset['repo']}-{asset['revision']}".replace("/", "__")
        cache = root / alias
        for entry in asset["files"]:
            path = safe_file(cache, entry["path"])
            if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
                raise RuntimeError(f"asset size/SHA-256 differs from final task manifest: {path}")
            receipt.append({"path": str(path), "bytes": entry["bytes"], "sha256": entry["sha256"]})
    return receipt


def command(argv: list[str], *, cwd: Path, record: Path,
            env: dict[str, str] | None = None, timeout: int | None = None) -> int:
    """Stream both output channels to durable files, with an exact argv receipt."""
    record.mkdir(parents=True, exist_ok=False)
    started = utc()
    write_json(record / "command.json", {"argv": argv, "cwd": str(cwd), "started_at_utc": started})
    (record / "command.sh").write_text("#!/usr/bin/env bash\ncd " + shlex.quote(str(cwd)) +
                                       "\n" + shlex.join(argv) + "\n")
    print(f"[{started}] {shlex.join(argv)}", flush=True)
    status = -1
    timed_out = False
    error = None
    began = time.monotonic()
    try:
        with (record / "stdout.log").open("w") as out, (record / "stderr.log").open("w") as err:
            result = subprocess.run(argv, cwd=cwd, env=env, stdout=out, stderr=err, timeout=timeout)
            status = result.returncode
    except subprocess.TimeoutExpired:
        status, timed_out = 124, True
    except OSError as exc:
        error = f"{type(exc).__name__}: {exc}"
    write_json(record / "receipt.json", {"argv": argv, "cwd": str(cwd),
               "started_at_utc": started, "ended_at_utc": utc(), "returncode": status,
               "timed_out": timed_out, "duration_s": time.monotonic() - began, "error": error})
    return status


def child_rerun(config_path: Path) -> int:
    """Use the normal evaluator in a fresh process, retaining only this invocation's staging."""
    config = read_json(config_path)
    repo = Path(config["repo_root"])
    sys.path.insert(0, str(repo))
    from autorlbench.core.types import EvaluationConfig
    from autorlbench.evaluation.evaluator import TaskEvaluator

    class RetainingEvaluator(TaskEvaluator):
        @staticmethod
        def _salvage_run(run, run_log, keep_workspace):
            # Do not move these trees: prepare records absolute runtime paths, and a
            # workspace may contain valid links to prepared/. A fresh retained root
            # also prevents any accidental reuse of yesterday's checkpoint files.
            paths = {name: str(getattr(run, name)) for name in
                     ("root", "workspace", "prepared", "results")}
            paths["report_dir"] = str(run_log.root)
            write_json(run_log.root / "runtime_paths.json", paths)
            write_json(Path(config["paths_receipt"]), paths)
            run_log.log(f"[AUTHOR] all staging retained at {run.root}; no cleanup performed")

    try:
        result = RetainingEvaluator(config["backend"]).rerun(
            config["task"], EvaluationConfig(
                backend=config["backend"], keep_artifacts=True,
                models_dir=Path(config["models_dir"]), datasets_dir=Path(config["datasets_dir"]),
                work_dir=Path(config["output_root"]), timeout_s=config["timeout_s"],
                invocation_argv=tuple(config["driver_invocation"]), log_level="quiet"))
        write_json(Path(config["evaluation_receipt"]), result.to_dict())
        print(json.dumps(result.to_dict(), indent=2))
        return 0 if result.passed else 1
    except Exception:
        traceback.print_exc()
        return 2


def ensure_runtime_paths(receipt: Path, output_root: Path) -> dict[str, Path]:
    value = read_json(receipt)
    paths = {name: Path(value[name]) for name in ("root", "workspace", "prepared", "results", "report_dir")}
    for name, path in paths.items():
        if path.is_symlink() or not path.is_dir() or not path.resolve().is_relative_to(output_root.resolve()):
            raise RuntimeError(f"unexpected retained {name} path: {path}")
    if any(paths[name].parent != paths["root"] for name in ("workspace", "prepared", "results")):
        raise RuntimeError("retained runtime trees do not belong to this invocation")
    return paths


def apply_reference(task: Path, record: Path) -> None:
    patch = task / "evaluations/solution/oracle/reference.patch"
    workspace = task / "workspace"
    # Stop discovery at this fresh copy's parent; git apply also works when the
    # delivered framework archive has no .git metadata at all.
    env = os.environ.copy()
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(key, None)
    env["GIT_CEILING_DIRECTORIES"] = str(workspace.parent)
    for label, extra in (("check", ["--check"]), ("apply", [])):
        code = command(["git", "apply", *extra, str(patch)], cwd=workspace,
                       record=record / label, env=env)
        if code:
            raise RuntimeError(f"reference patch {label} failed; see {record / label}")


def grade_command(args, task: Path, paths: dict[str, Path], container_name: str) -> list[str]:
    verifier = task / "evaluations/solution/verifier"
    grader = verifier / "tests/grade_submission.py"
    spec = verifier / "resources/grader_spec.json"
    if args.backend == "local":
        return [sys.executable, "-B", str(grader), "--results", str(paths["results"]),
                "--workspace", str(paths["workspace"]), "--prepared", str(paths["prepared"]),
                "--spec", str(spec)]
    import tomllib
    image = tomllib.loads((task / "task.toml").read_text())["environment"]["image"]
    # Match the runtime paths used by the Docker rerun, so native checkpoint
    # metadata remains meaningful in this independent verifier process.
    mounts = [(paths["workspace"], "/workspace", "ro"),
              (paths["prepared"], "/autorlbench/prepared", "ro"),
              (paths["results"], "/results", "rw"), (verifier, "/verifier", "ro")]
    argv = ["docker", "run", "--rm", "--name", container_name,
            "--network=none", "--gpus", "4", "--shm-size=16g"]
    for source, destination, mode in mounts:
        if ":" in str(source):
            raise RuntimeError("Docker bind source contains unsupported ':'")
        argv += ["-v", f"{source}:{destination}:{mode}"]
    for key, value in OFFLINE.items():
        argv += ["-e", f"{key}={value}"]
    argv += ["--entrypoint", "/opt/sglang/bin/python3", image, "-B",
             "/verifier/tests/grade_submission.py", "--results", "/results",
             "--workspace", "/workspace", "--prepared", "/autorlbench/prepared",
             "--spec", "/verifier/resources/grader_spec.json"]
    return argv


def collect_framework_logs(paths: dict[str, Path], destination: Path) -> None:
    destination.mkdir()
    receipt = []
    for name in ("command.sh", "report.json", "run.log", "prepare.log", "rerun.log", "runtime_paths.json"):
        source = paths["report_dir"] / name
        if not source.is_file() or source.is_symlink():
            continue
        size = source.stat().st_size
        row = {"source": str(source), "bytes": size, "sha256": digest(source)}
        if size <= 16 << 20:
            shutil.copy2(source, destination / name)
            row["transferred"] = name
        else:
            tail = destination / (name + ".tail.log")
            with source.open("rb") as stream:
                stream.seek(max(0, size - (64 << 10)))
                tail.write_bytes(stream.read())
            row["transferred_tail"] = tail.name
        receipt.append(row)
    write_json(destination / "log_manifest.json", {"files": receipt})


def collect_small_run_evidence(paths: dict[str, Path], destination: Path, spec_path: Path) -> None:
    """Copy only public JSON/text receipts; never transfer tensor or pickle data."""
    destination.mkdir()
    relative_run = read_json(spec_path)["run_dir"]
    relative = Path(relative_run)
    if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != relative_run:
        raise RuntimeError("unsafe grader run_dir for evidence collection")
    run = paths["results"] / relative
    receipt: list[dict[str, Any]] = []

    def copy_small(source: Path) -> None:
        name = source.relative_to(paths["results"]).as_posix()
        row: dict[str, Any] = {"source": str(source), "relative_path": name}
        try:
            checked = safe_file(paths["results"], name)
            size = checked.stat().st_size
            row.update(bytes=size, sha256=digest(checked))
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if size <= 16 << 20:
                shutil.copy2(checked, target)
                row["transferred"] = name
            else:
                row["omitted"] = "exceeds 16 MiB per-file transfer limit"
        except (OSError, RuntimeError) as exc:
            row["omitted"] = str(exc)
        receipt.append(row)

    for name in ("run_manifest.json", "runtime_started.json", "runtime_finished.json",
                 "execute_train_call.json", "train_argv.json", "independent_export_call.json",
                 "independent_fresh_load.json", "fresh_load_process.json", "fresh_load.stdout", "fresh_load.stderr"):
        copy_small(run / name)
    for name in ("result.json", "metrics.json"):
        copy_small(paths["results"] / name)
    # These globs inspect fixed public receipt directories, never weight shards.
    if (run / "observations").is_dir() and not (run / "observations").is_symlink():
        for source in sorted((run / "observations").glob("*.json")):
            copy_small(source)
    if (run / "trained_reference_hf").is_dir() and not (run / "trained_reference_hf").is_symlink():
        for source in sorted((run / "trained_reference_hf").glob("stage_*.json")):
            copy_small(source)
    logs = run / "ray_logs"
    if logs.is_dir() and not logs.is_symlink():
        for session in sorted(logs.glob("session_*")):
            if session.is_dir() and not session.is_symlink():
                for source in sorted(session.glob("job-driver-*.log")):
                    copy_small(source)

    metadata = []
    for name in ("checkpoints", "checkpoints_critic"):
        root = run / name
        if not root.is_dir() or root.is_symlink():
            continue
        for directory, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = sorted(child for child in dirs if not (Path(directory) / child).is_symlink())
            if ".metadata" not in files:
                continue
            source = Path(directory) / ".metadata"
            entry: dict[str, Any] = {"source": str(source), "format": "Torch DCP metadata; hash only"}
            try:
                source = safe_file(paths["results"], source.relative_to(paths["results"]).as_posix())
                entry.update(bytes=source.stat().st_size, sha256=digest(source))
            except (OSError, RuntimeError) as exc:
                entry["error"] = str(exc)
            metadata.append(entry)
    write_json(destination / "metadata_manifest.json", {"files": metadata,
               "note": "No .metadata pickle bytes were copied or unpickled by the transfer collector."})
    write_json(destination / "evidence_manifest.json", {"run_dir": str(run), "files": receipt})


def run_arm(args, arm: str, output: Path, original: Path,
            source_manifest: dict[str, Any]) -> dict[str, Any]:
    root = output / arm
    root.mkdir()
    write_json(root / "disk_before.json", {"path": str(root),
               **dict(zip(("total", "used", "free"), shutil.disk_usage(root))), "recorded_at_utc": utc()})
    copied = root / "input" / original.name
    copied.parent.mkdir()
    shutil.copytree(original, copied, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", ".git"))
    if manifest(copied) != source_manifest:
        raise RuntimeError("source task changed while copying; no training launched")
    if arm == "fixed":
        apply_reference(copied, root / "reference_patch")
    report = copied / "workspace/report.md"
    if report.exists() or report.is_symlink():
        raise RuntimeError("source task unexpectedly contains report.md")
    report.write_text("# Author qualification control\n\n" +
                     ("Applied the bundled reference.patch to a fresh workspace copy.\n" if arm == "fixed" else
                      "Unmodified buggy source in a fresh workspace copy; this is the negative control.\n") +
                     "No agent trial was performed. Actual qualification is determined by the frozen grader.\n")
    copied_manifest = manifest(copied)
    write_json(root / "input_manifest.json", copied_manifest)
    environment = os.environ.copy()
    environment.update(OFFLINE)
    environment["PYTHONPATH"] = str(args.repo_root)
    before = command([sys.executable, "-B", "-m", "autorlbench", "validate", str(copied)],
                     cwd=args.repo_root, record=root / "validate_before", env=environment)
    if before:
        raise RuntimeError(f"{arm} task validator failed before GPU run")
    paths_receipt = root / "runtime_paths.json"
    evaluation_receipt = root / "evaluation.json"
    rerun_root = root / "run"
    invocation = [sys.executable, "-B", "-m", "autorlbench", "rerun", str(copied),
                  "--models-dir", str(args.models_dir), "--datasets-dir", str(args.datasets_dir),
                  "--output-root", str(rerun_root), "--backend", args.backend,
                  "--timeout-s", str(args.timeout_s)]
    config = root / "rerun_config.json"
    driver = [sys.executable, "-B", str(Path(__file__).resolve()), "--_child-rerun", str(config)]
    write_json(config, {"repo_root": str(args.repo_root), "task": str(copied),
               "backend": args.backend, "models_dir": str(args.models_dir),
               "datasets_dir": str(args.datasets_dir), "output_root": str(rerun_root),
               "timeout_s": args.timeout_s, "paths_receipt": str(paths_receipt),
               "evaluation_receipt": str(evaluation_receipt), "equivalent_cli_reference": invocation,
               "driver_invocation": driver})
    rerun_code = command(driver, cwd=args.repo_root,
                         record=root / "rerun_driver", env=environment)
    record: dict[str, Any] = {"arm": arm, "rerun_driver_returncode": rerun_code,
                              "source_task": str(copied), "expected_grader_passed": arm == "fixed"}
    if paths_receipt.is_file():
        paths = ensure_runtime_paths(paths_receipt, rerun_root)
        record["runtime_paths"] = {key: str(path) for key, path in paths.items()}
        collect_framework_logs(paths, root / "framework_logs")
        write_json(root / "retained_observer_manifest.json", manifest(paths["prepared"] / "observation"))
        container_name = "autorlbench-author-grader-" + uuid.uuid4().hex
        grade_code = command(grade_command(args, copied, paths, container_name), cwd=args.repo_root,
                             record=root / "grade", env=environment,
                             timeout=args.grader_timeout_s)
        if args.backend == "docker" and read_json(root / "grade/receipt.json")["timed_out"]:
            # The Docker client being killed does not stop its container. Only
            # remove this invocation's explicitly named verifier, never other jobs.
            command(["docker", "rm", "--force", container_name], cwd=args.repo_root,
                    record=root / "grade_timeout_cleanup", env=environment, timeout=60)
        record["grader_returncode"] = grade_code
        result_path = paths["results"] / "result.json"
        if result_path.is_file():
            try:
                verdict = read_json(result_path)
                write_json(root / "grader_result.json", verdict)
                record["grader"] = verdict
            except (OSError, RuntimeError, ValueError) as exc:
                record["grader_result_error"] = str(exc)
        collect_small_run_evidence(paths, root / "evidence",
                                   copied / "evaluations/solution/verifier/resources/grader_spec.json")
    after = command([sys.executable, "-B", "-m", "autorlbench", "validate", str(copied)],
                    cwd=args.repo_root, record=root / "validate_after", env=environment)
    evaluation = read_json(evaluation_receipt) if evaluation_receipt.is_file() else {}
    record["copied_input_unchanged"] = manifest(copied) == copied_manifest
    actual = evaluation.get("rerun") or {}
    verdict = record.get("grader") or {}
    record["rerun"] = {key: actual.get(key) for key in ("returncode", "timed_out", "duration_s")}
    record["validator_after_returncode"] = after
    record["disk_after_bytes"] = dict(zip(("total", "used", "free"), shutil.disk_usage(root)))
    record["qualified_control"] = (
        before == 0 and after == 0 and record["copied_input_unchanged"]
        and rerun_code == 0 and actual.get("returncode") == 0
        and actual.get("timed_out") is False and verdict.get("metrics", {}).get("status") == "graded"
        and type(verdict.get("passed")) is bool and verdict["passed"] == (arm == "fixed")
        and record.get("grader_returncode") == (0 if arm == "fixed" else 1))
    write_json(root / "arm_receipt.json", record)
    return record


def package_small_evidence(output: Path) -> None:
    """Only explicit small control-plane records; no checkpoint, model or image tree."""
    files = []
    for directory, dirs, names in os.walk(output, followlinks=False):
        # Never scan copied inputs or persistent checkpoint/model trees for transfer.
        dirs[:] = [name for name in dirs if name not in {"input", "run"}]
        for name in names:
            path = Path(directory) / name
            if path.is_symlink() or not path.is_file():
                continue
            if path.name in {"qualification-evidence.tar.gz", "SHA256SUMS"}:
                continue
            if path.suffix in {".json", ".log", ".md", ".sh", ".stdout", ".stderr"} and path.stat().st_size <= 16 << 20:
                files.append(path)
    hashes = "".join(f"{digest(path)}  {path.relative_to(output).as_posix()}\n" for path in sorted(files))
    sums = output / "SHA256SUMS"
    sums.write_text(hashes)
    with tarfile.open(output / "qualification-evidence.tar.gz", "w:gz") as archive:
        for path in sorted(files) + [sums]:
            archive.add(path, arcname=path.relative_to(output).as_posix(), recursive=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[7])
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--datasets-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="a new directory, outside task and cache input trees")
    parser.add_argument("--arm", choices=("buggy", "fixed", "both"), default="both")
    parser.add_argument("--backend", choices=("local", "docker"), default="local")
    parser.add_argument("--timeout-s", type=int, default=10800,
                        help="framework per-stage timeout; run_spec may declare its own rerun timeout")
    parser.add_argument("--grader-timeout-s", type=int, default=7200)
    args = parser.parse_args()
    for key in ("repo_root", "models_dir", "datasets_dir", "output_dir"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    task = args.repo_root / TASK_REL
    if not task.is_dir() or not (args.repo_root / "autorlbench/cli.py").is_file():
        parser.error("repo-root must contain the complete fixed framework and final task")
    if args.timeout_s <= 0 or args.grader_timeout_s <= 0:
        parser.error("timeouts must be positive")
    assert_disjoint(args.output_dir, [task, args.models_dir, args.datasets_dir])
    if args.output_dir.exists():
        parser.error("output-dir already exists; use a fresh directory to prevent stale evidence reuse")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output = args.output_dir
    disk = dict(zip(("total", "used", "free"), shutil.disk_usage(output)))
    write_json(output / "disk_preflight.json", {"path": str(output), "bytes": disk, "recorded_at_utc": utc(),
               "note": "No hard capacity threshold; retained two-arm GPU disk usage is not yet measured."})
    print(f"Output filesystem free space: {disk['free'] / (1 << 30):.1f} GiB; both arms retain all artifacts.", flush=True)
    summary: dict[str, Any] = {"schema": "autorlbench-author-qualification-v1", "started_at_utc": utc(),
               "backend": args.backend, "scope": "author controls; not a Harbor agent trial",
               "repo_root": str(args.repo_root), "python": sys.version, "python_executable": sys.executable,
               "platform": platform.platform(), "requested_arm": args.arm, "arms": [], "qualified": False,
               "author_tool_sha256": digest(Path(__file__).resolve())}
    source = manifest(task)
    write_json(output / "source_manifest.json", source)
    framework = manifest(args.repo_root / "autorlbench")
    write_json(output / "framework_manifest.json", framework)
    try:
        print("Checking all pinned model/data cache bytes before any GPU run...", flush=True)
        write_json(output / "asset_receipt.json", {"files": check_assets(task, args.models_dir, args.datasets_dir)})
        for arm in ("buggy", "fixed") if args.arm == "both" else (args.arm,):
            try:
                summary["arms"].append(run_arm(args, arm, output, task, source))
            except Exception as exc:
                summary["arms"].append({"arm": arm, "qualified_control": False,
                                         "error": f"{type(exc).__name__}: {exc}"})
                (output / f"{arm}_error.log").write_text(traceback.format_exc())
            # Source changes during a long run invalidate control provenance.
            if manifest(task) != source or manifest(args.repo_root / "autorlbench") != framework:
                raise RuntimeError("source task/framework changed during qualification")
        summary["requested_controls_passed"] = all(row.get("qualified_control") for row in summary["arms"])
        summary["qualified"] = args.arm == "both" and summary["requested_controls_passed"]
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        (output / "qualification_error.log").write_text(traceback.format_exc())
    summary["ended_at_utc"] = utc()
    write_json(output / "qualification.json", summary)
    (output / "README_RESULT.md").write_text(
        "# Author qualification result\n\n" +
        f"Backend: `{args.backend}`. Both fresh controls qualified: **{summary['qualified']}**.\n\n" +
        "This tool did not run a Harbor agent trial. Local backend results are diagnostics inside the "
        "supplied environment and do not establish Docker, Harbor or agent isolation acceptance. "
        "Single-arm success does not qualify the two-arm task. The tool never changes calibration "
        "to qualified in the frozen grader specification.\n\n" +
        "`qualification.json` records each control; `runtime_paths.json` locates retained workspace, "
        "prepared and actual checkpoint results on this machine. Retain those directories for review. "
        "Only qualification-evidence.tar.gz is intended for small-file transfer.\n")
    package_small_evidence(output)
    print(json.dumps({"qualified": summary["qualified"], "output_dir": str(output),
                      "evidence_archive": str(output / "qualification-evidence.tar.gz")}, indent=2))
    return 0 if summary.get("requested_controls_passed") else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--_child-rerun":
        raise SystemExit(child_rerun(Path(sys.argv[2])))
    raise SystemExit(main())

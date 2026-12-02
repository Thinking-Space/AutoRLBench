"""Run submitted training code in a disposable container without grading inputs."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import uuid

from ..runtimes import agent_isolation
from ..runtimes.base import AUTORLBENCH_ACTIVATE_BODY, OFFLINE_ENV
from .image_environment import DEFAULT_PATH, image_environment
from .container_io import export_container_tree, import_runtime_inputs


def validate_export(root: Path, *, links: bool = False) -> None:
    """Never follow an agent-controlled path on the host or into verifier data."""
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError("artifact root must be a real directory")
    def fail(error):
        raise error
    for current, dirs, files in os.walk(root, followlinks=False, onerror=fail):
        for name in dirs + files:
            path = Path(current) / name
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                target = PurePosixPath(os.readlink(path))
                if not links:
                    raise RuntimeError("rerun output contains a symlink")
                if target.is_absolute():
                    if not any(target.is_relative_to(base) for base in ("/workspace", "/autorlbench/prepared")) or ".." in target.parts:
                        raise RuntimeError("submitted link escapes runtime inputs")
                elif not path.resolve().is_relative_to(root.resolve()):
                    raise RuntimeError("submitted relative link escapes runtime inputs")
            elif not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                raise RuntimeError("artifact contains a special file")
            elif stat.S_ISREG(mode) and path.stat().st_nlink != 1:
                raise RuntimeError("artifact contains shared hardlinks")


def artifact_path(trial: Path, relative: str) -> Path:
    root = trial / "artifacts"
    path = root / relative
    for candidate in (root, *(root / parent for parent in reversed(path.relative_to(root).parents))):
        if candidate.is_symlink() or not candidate.is_dir():
            raise RuntimeError("artifact ancestor must be a real directory")
    return path


def rerun_argv(control: dict, name: str, workspace: Path, prepared: Path, results: Path,
               *, image_env: dict | None = None, staging_root: str = "/autorlbench-inputs") -> list[str]:
    argv = ["docker", "create", "--name", name, "--network=none", "--ipc=private",
            "--cap-drop=ALL", "--security-opt=no-new-privileges:true", "--user=0:0", "--init", "--restart=no",
            "--workdir=/", "--entrypoint=/usr/bin/env", "--shm-size=32g",
            "--no-healthcheck", "--cgroupns=private", "--pids-limit=4096",
            "--env", "LD_PRELOAD=", "--env", "LD_AUDIT=", "--env", "BASH_ENV=", "--env", "ENV="]
    for key, value in (image_env or {}).items():
        argv += ["--env", f"{key}={value}"]
    if control["gpus"]:
        argv += ["--gpus", str(control["gpus"])]
    spec = control["spec"]
    runtime_env = {key: value for key, value in (image_env or {}).items()
                   if key in {"PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
                              "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES"}}
    environment = {
        "PATH": DEFAULT_PATH, **runtime_env,
        "HOME": "/tmp/home", "LANG": "C.UTF-8", "AUTORLBENCH_STAGE": "rerun",
        "AUTORLBENCH_WORKSPACE": "/workspace", "AUTORLBENCH_RESULTS": "/logs/artifacts",
        "AUTORLBENCH_PREPARED": "/autorlbench/prepared", "PYTHONUNBUFFERED": "1",
        **OFFLINE_ENV, **control.get("env", {}), **spec["env"],
    }
    for key, value in environment.items():
        if key in {"BASH_ENV", "ENV", "LD_PRELOAD", "LD_AUDIT"} or any(word in key.upper() for word in ("API_KEY", "AUTH_TOKEN", "BASE_URL", "PROXY")):
            if key not in OFFLINE_ENV:
                raise RuntimeError("credentials or startup overrides in rerun configuration")
    guard_source = Path(agent_isolation.__file__).read_text().replace(
        'if __name__ == "__main__":\n    isolate_agent_filesystem()',
        'if __name__ == "__main__":\n    isolate_agent_filesystem(force_frameworks=FRAMEWORKS)',
    )
    guard = "python3 -I -c " + shlex.quote(guard_source)
    # An isolation failure is not a failed training attempt. Reserve 96 so the
    # host adapter refuses to run the grader when this prerequisite fails.
    # Docker copies public inputs into a fresh random directory in the stopped
    # container. Replace image paths rather than merging into a comparison copy.
    # No candidate-owned inode is ever created in the host's workspace/cache.
    staging = shlex.quote(staging_root)
    setup = f'''set -e
test -d {staging} && test ! -L {staging} || exit 96
test -d {staging}/workspace && test ! -L {staging}/workspace || exit 96
test -d {staging}/autorlbench && test ! -L {staging}/autorlbench || exit 96
test -d {staging}/autorlbench/prepared && test ! -L {staging}/autorlbench/prepared || exit 96
rm -rf -- /workspace /autorlbench /logs
mkdir -p /autorlbench /logs/artifacts /tmp/home
mv -- {staging}/workspace /workspace
mv -- {staging}/autorlbench/prepared /autorlbench/prepared
rm -rf -- {staging}
cd /workspace
'''
    script = setup + guard + " || exit 96\n" + AUTORLBENCH_ACTIVATE_BODY + "\nexec bash -c " + shlex.quote(spec["command"])
    argv += [control["image"], "-i", *(f"{key}={value}" for key, value in environment.items()),
             "/bin/bash", "--noprofile", "--norc", "-c", script]
    return argv


def run_isolated(control: dict, trial: Path, cancelled: threading.Event | None = None) -> int:
    log_roots = []
    for relative in control["spec"]["log_roots"]:
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts or str(path) in {".", ""}:
            raise RuntimeError("invalid rerun output root")
        if any(path == other or path in other.parents or other in path.parents for other in log_roots):
            raise RuntimeError("overlapping rerun output roots")
        log_roots.append(path)
    artifacts = trial / "artifacts"
    workspace = artifact_path(trial, "workspace")
    prepared = artifact_path(trial, "autorlbench/prepared")
    validate_export(workspace, links=True)
    validate_export(prepared, links=True)
    report = workspace / "report.md"
    if report.is_symlink() or not report.is_file() or not report.stat().st_size:
        return 0  # The trusted wrapper applies the report gate without a rerun.
    if cancelled is not None and cancelled.is_set():
        return 124
    identity, image_env = image_environment(control["image"])
    control = {**control, "image": identity}
    if cancelled is not None and cancelled.is_set():
        return 124
    name = "autorlbench-rerun-" + uuid.uuid4().hex
    staging_root = "/autorlbench-inputs-" + uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix="rerun-", dir=trial) as temporary:
        temporary = Path(temporary)
        results = temporary / "results"
        results.mkdir()
        # Candidate writes stay in the disposable container layer. Only declared
        # experiment logs are safely copied back after confirmed shutdown.
        created = False
        interrupted = False
        try:
            subprocess.run(rerun_argv(control, name, workspace, prepared, results, image_env=image_env,
                                      staging_root=staging_root), check=True, capture_output=True, text=True, timeout=120)
            created = True
            record = json.loads(subprocess.run(["docker", "inspect", name], check=True, capture_output=True, text=True, timeout=30).stdout)[0]
            mounts = record.get("Mounts", [])
            if mounts:
                raise RuntimeError("rerun image declares unexpected mounts")
            host = record.get("HostConfig", {})
            if (host.get("NetworkMode") != "none" or host.get("IpcMode") != "private"
                    or host.get("Privileged") or host.get("PidMode") or host.get("CapAdd")
                    or host.get("UTSMode") or host.get("UsernsMode") == "host"
                    or host.get("CgroupnsMode") != "private" or host.get("VolumesFrom")
                    or host.get("RestartPolicy", {}).get("Name", "no") not in {"", "no"}
                    or "ALL" not in {str(value).upper() for value in host.get("CapDrop", [])}
                    or not any(value in {"no-new-privileges", "no-new-privileges:true"}
                               for value in host.get("SecurityOpt", []))):
                raise RuntimeError("rerun container isolation does not match its requested policy")
            import_runtime_inputs(name, {workspace: "/workspace", prepared: "/autorlbench/prepared"},
                                  staging_root=staging_root, cancelled=cancelled)
            if cancelled is not None and cancelled.is_set():
                return 124
            (trial / "verifier").mkdir(exist_ok=True)
            with (trial / "verifier/autorlbench-run.log").open("wb") as log:
                process = subprocess.Popen(["docker", "start", "--attach", name], stdout=log, stderr=subprocess.STDOUT)
                try:
                    deadline = time.monotonic() + (control["spec"]["timeout_s"] or 86400)
                    while process.poll() is None:
                        if (cancelled is not None and cancelled.is_set()) or time.monotonic() >= deadline:
                            interrupted = True
                            subprocess.run(["docker", "kill", name], check=True, capture_output=True, timeout=30)
                            process.wait(timeout=30)
                            break
                        try:
                            process.wait(timeout=0.5)
                        except subprocess.TimeoutExpired:
                            pass
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
            state = json.loads(subprocess.run(["docker", "inspect", name], check=True, capture_output=True, text=True, timeout=30).stdout)[0]["State"]
            if (any(state.get(flag) is not False for flag in ("Running", "Paused", "Restarting"))
                    or state.get("Status") != "exited"):
                raise RuntimeError("rerun container shutdown is not confirmed")
            exit_code = 124 if interrupted else int(state["ExitCode"])
            if exit_code == 96:
                raise RuntimeError("rerun image isolation failed before training")
            if cancelled is not None and cancelled.is_set():
                return 124
            results = export_container_tree(name, "/logs/artifacts", results, cancelled=cancelled)
        finally:
            if created:
                # A failed kill/removal is an infrastructure error, never a grade.
                subprocess.run(["docker", "rm", "--force", name], check=True, capture_output=True, timeout=60)
            else:
                # A timed-out create can still have created a daemon-side
                # container. Remove by the unique name even without its reply.
                removal = subprocess.run(["docker", "rm", "--force", name], check=False,
                                         capture_output=True, text=True, timeout=60)
                if removal.returncode and "No such container" not in removal.stderr:
                    raise RuntimeError("cannot confirm cleanup after a failed rerun create")
        validate_export(results)
        destination = artifact_path(trial, "logs/artifacts")
        validate_export(destination)
        for relative in log_roots:
            target = destination / relative
            if target.exists():
                shutil.rmtree(target) if target.is_dir() else target.unlink()
            source = results / relative
            if source.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(source, target) if source.is_dir() else shutil.copy2(source, target)
        return exit_code


class IsolatedRerunMixin:
    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        verifier = self._autorlbench_stage == "verifier"
        clean = {"BASH_ENV": "", "ENV": "", "PYTHONPATH": "", "PYTHONHOME": "",
                 "PYTHONUSERBASE": "/nonexistent", "PYTHONNOUSERSITE": "1",
                 "LD_PRELOAD": "", "LD_AUDIT": ""}
        if verifier:
            env = {**(env or {}), **clean}
        if self._autorlbench_stage == "verifier" and env and env.get("AUTORLBENCH_STAGE") == "verifier":
            # Only the host adapter supplies this receipt. The training container
            # never sees the verifier directory or its keys/control arguments.
            control_path = Path(self.environment_dir) / "autorlbench-rerun.json"
            control = json.loads(control_path.read_text())
            trial = Path(self.trial_paths.trial_dir)
            # Includes issue answers and preexisting result paths, before any
            # trusted grader follows paths supplied by an agent.
            for relative, links in (("workspace", True), ("autorlbench/prepared", True), ("logs/artifacts", False)):
                validate_export(artifact_path(trial, relative), links=links)
            if not getattr(self, "_rerun_finished", False):
                if control["level"] == "solution" and control["spec"] is not None:
                    cancelled = threading.Event()
                    worker = asyncio.create_task(asyncio.to_thread(run_isolated, control, trial, cancelled))
                    try:
                        code = await asyncio.shield(worker)
                    except asyncio.CancelledError:
                        cancelled.set()
                        await asyncio.shield(worker)
                        raise
                else:
                    code = 0
                self._rerun_exit_code = code
                # Harbor restores collected artifacts before entering here.
                # Its Docker provider normally copies rather than bind-mounts
                # them, so host-side rerun outputs must be uploaded explicitly.
                # Replace the entire results tree to remove stale agent logs.
                if getattr(self, "auto_mounting", False):
                    raise RuntimeError("rerun verifier requires copied artifacts, not automatic host mounts")
                cleaned = await super().exec(
                    "/bin/rm -rf -- /logs/artifacts && /bin/mkdir -p /logs/artifacts",
                    cwd="/tests", env=clean, timeout_sec=60, user=user,
                )
                if getattr(cleaned, "return_code", None) != 0:
                    raise RuntimeError("cannot clear stale verifier artifacts")
                await self.upload_dir(trial / "artifacts/logs/artifacts", "/logs/artifacts")
                self._rerun_finished = True
            env = {**env, "AUTORLBENCH_RERUN_EXIT_CODE": str(self._rerun_exit_code),
                   **clean}
            cwd = "/tests"
        return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)

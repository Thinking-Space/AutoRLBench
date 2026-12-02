"""Harbor environment adapter that keeps grading files outside the agent.

Only providers with a checked stop operation are supported. The verifier checks
a host-only stop receipt before starting, because Harbor may catch stop errors.
"""
from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import stat
import tempfile

from .image_environment import image_environment


def restore_runtime_links(root: Path, links: list) -> None:
    """Restore validated absolute runtime links dropped by Harbor's tar filter.

    This function is also executed verbatim in the verifier with Python -I.
    Never dereference a submitted parent or replace an existing object.
    """
    for parent in (*reversed(root.parents), root):
        if not stat.S_ISDIR(parent.lstat().st_mode):
            raise RuntimeError("runtime link root must have real directory ancestors")
    for relative, destination in links:
        name = PurePosixPath(relative)
        target = PurePosixPath(destination)
        if (name.is_absolute() or ".." in name.parts or str(name) in {".", ""}
                or not target.is_absolute() or ".." in target.parts
                or not any(target.is_relative_to(base) for base in ("/workspace", "/autorlbench/prepared"))):
            raise RuntimeError("invalid submitted runtime link")
        path = root / relative
        for parent in reversed(path.relative_to(root).parents):
            if not stat.S_ISDIR((root / parent).lstat().st_mode):
                raise RuntimeError("submitted runtime link parent is not a real directory")
        try:
            os.symlink(destination, path)
        except FileExistsError:
            if not stat.S_ISLNK(path.lstat().st_mode) or os.readlink(path) != destination:
                raise RuntimeError("refusing to replace existing runtime input")


def guarded_environment_args(args):
    selected = "docker"
    cleaned = []
    skip = False
    for index, arg in enumerate(args):
        if skip:
            skip = False
            continue
        name, separator, inline = arg.partition("=")
        if name in {"--environment-import-path", "--env-import-path"}:
            raise ValueError("custom environments require an audited AutoRLBench isolation adapter")
        if name not in {"--env", "-e"}:
            cleaned.append(arg)
            continue
        if separator:
            selected = inline
        else:
            if index + 1 >= len(args):
                raise ValueError(f"missing value for {name}")
            selected = args[index + 1]
            skip = True
    if selected != "docker":
        raise ValueError(f"environment {selected!r} has no verified stop and inference isolation adapter")
    return [*cleaned, "--env", f"{__name__}:GuardedDockerEnvironment"]


def _container_ids(output: str) -> tuple[str, ...]:
    identifiers = tuple(output.split())
    if not identifiers or len(set(identifiers)) != len(identifiers) or any(
        re.fullmatch(r"[a-f0-9]{64}", identifier) is None for identifier in identifiers
    ):
        raise RuntimeError("cannot identify every agent environment container")
    return identifiers


def _stopped_services(output: str, identifiers: tuple[str, ...]) -> None:
    """Require engine proof for every container identified before Compose stop.

    An empty Compose response can mean a lost project name or changed config,
    so it cannot establish that the original agent processes are gone.
    """
    try:
        records = json.loads(output)
    except ValueError as error:
        raise RuntimeError("agent shutdown did not return engine evidence") from error
    if not isinstance(records, list) or len(records) != len(identifiers):
        raise RuntimeError("agent shutdown evidence omitted containers")
    if any(not isinstance(record, dict) for record in records) or {record.get("Id") for record in records} != set(identifiers):
        raise RuntimeError("agent shutdown evidence does not match its containers")
    for record in records:
        state = record.get("State", {})
        if not isinstance(state, dict) or state.get("Status") not in {"exited", "dead", "created"} or any(
            state.get(flag) is not False for flag in ("Running", "Paused", "Restarting")
        ):
            raise RuntimeError("agent environment still has live or unverified containers")
    if not identifiers:
        raise RuntimeError("agent environment still has live or unverified containers")


class IsolatedEnvironment:
    def __init__(self, *args, **kwargs):
        config = kwargs["task_env_config"]
        stage = config.env.get("AUTORLBENCH_STAGE")
        if stage not in {"agent", "verifier"}:
            raise ValueError("environment is missing its trusted AutoRLBench stage")
        if kwargs.get("stream") or kwargs.get("keep_containers"):
            raise ValueError("retained agent environments are disabled")
        self._autorlbench_stage = stage
        self._autorlbench_stop_receipt = Path(kwargs["trial_paths"].trial_dir) / "autorlbench-agent-stopped.json"
        self._autorlbench_started = False
        self._autorlbench_verifier_private = None
        self._autorlbench_runtime_links = {}
        if stage == "agent":
            self._autorlbench_stop_receipt.unlink(missing_ok=True)
            # Harbor auto-mounts verifier logs even in separate mode. Remove
            # that channel entirely; stopping is an additional independent gate.
            kwargs["auto_mounts"] = [
                mount for mount in kwargs.get("auto_mounts", [])
                if str(mount.get("target", "")).rstrip("/") != "/logs/verifier"
            ]
        super().__init__(*args, **kwargs)

    async def start(self, force_build: bool):
        if self._autorlbench_stage == "agent":
            # A reused environment object must not retain a prior successful
            # shutdown receipt if its next start or stop fails.
            self._autorlbench_stop_receipt.unlink(missing_ok=True)
            self._autorlbench_started = False
        if self._autorlbench_stage == "verifier":
            if force_build:
                raise RuntimeError("verifier isolation requires a prebuilt inspected image")
            try:
                receipt = json.loads(self._autorlbench_stop_receipt.read_text())
            except (OSError, ValueError) as error:
                raise RuntimeError("refusing verification without confirmed agent shutdown") from error
            if receipt != {"stopped": True}:
                raise RuntimeError("agent shutdown was not confirmed")
            # Harbor restores artifacts after start(). Validate the original
            # export now, before its tar transfer can silently drop an escaping
            # link or any submitted path can reach a trusted verifier file.
            from .harbor_rerun import artifact_path, validate_export
            trial = self._autorlbench_stop_receipt.parent
            for relative, links in (("workspace", True), ("autorlbench/prepared", True), ("logs/artifacts", False)):
                root = artifact_path(trial, relative)
                validate_export(root, links=links)
                if links:
                    absolute_links = []
                    for directory, dirs, files in os.walk(root, followlinks=False):
                        for name in dirs + files:
                            path = Path(directory) / name
                            if stat.S_ISLNK(path.lstat().st_mode):
                                destination = os.readlink(path)
                                if PurePosixPath(destination).is_absolute():
                                    absolute_links.append((path.relative_to(root).as_posix(), destination))
                    self._autorlbench_runtime_links["/" + relative] = absolute_links
            tests = Path(self.environment_dir)
            if (tests / "test.sh").is_symlink() or not (tests / "test.sh").is_file():
                raise RuntimeError("trusted verifier entry point is missing")
            identity, overrides = await asyncio.to_thread(image_environment, self.task_env_config.docker_image)
            private = tempfile.TemporaryDirectory(prefix="autorlbench-verifier-")
            self._autorlbench_verifier_private = private
            overlay = Path(private.name) / "compose.json"
            overlay.write_text(json.dumps({"services": {"main": {
                "image": identity, "pull_policy": "never", "environment": overrides,
                "entrypoint": ["/bin/sleep"], "command": ["infinity"],
                "healthcheck": {"disable": True},
            }}}))
            # Harbor applies its trusted task env after extra Compose overlays.
            # Clear image metadata before the entrypoint or dynamic loader runs,
            # while preserving stage settings and separately supplied judge env.
            self.extra_docker_compose_paths.append(overlay)
        await super().start(force_build)
        self._autorlbench_started = True
        if self._autorlbench_stage == "verifier":
            # Harbor treats an explicit verifier docker_image as already
            # containing /tests (bundled_tests=True), so it disables both the
            # environment-directory upload and Verifier's tests upload. Our
            # image is the pinned dependency image; this host-owned directory
            # supplies the grader. Install it before Harbor restores submitted
            # artifacts or invokes any verifier command.
            cleared = await super().exec(
                command=("for root in /workspace /autorlbench /autorlbench/prepared /logs /logs/artifacts; do "
                         "test ! -L \"$root\" && { test ! -e \"$root\" || test -d \"$root\"; } || exit 96; done; "
                         "/bin/rm -rf -- /tests && /bin/mkdir -p /tests"),
                cwd="/", user="root", timeout_sec=60,
            )
            if cleared.return_code != 0:
                raise RuntimeError("cannot initialize the trusted verifier directory")
            await self.upload_dir(source_dir=tests, target_dir="/tests")
            checked = await super().exec(
                command="test -f /tests/test.sh && test ! -L /tests/test.sh",
                cwd="/tests", user="root", timeout_sec=30,
            )
            if checked.return_code != 0:
                raise RuntimeError("trusted verifier entry point was not installed")

    async def upload_dir(self, source_dir: Path | str, target_dir: str):
        await super().upload_dir(source_dir=source_dir, target_dir=target_dir)
        # Separate verification uses a tar data filter that removes every
        # absolute symlink, including valid prepared-asset references. Restore
        # only links cached from the original validated export. The upload
        # still retains Harbor's filtering for modes and all other entries.
        links = self._autorlbench_runtime_links.get(str(target_dir))
        if self._autorlbench_stage == "verifier" and links:
            script = ("import json, os, stat\nfrom pathlib import Path, PurePosixPath\n"
                      + inspect.getsource(restore_runtime_links)
                      + "\nrestore_runtime_links(Path(" + repr(str(target_dir)) + "), json.loads("
                      + repr(json.dumps(links)) + "))\n")
            result = await super().exec(
                command="python3 -I -c " + shlex.quote(script),
                cwd="/", user="root", timeout_sec=60,
            )
            if result.return_code != 0:
                raise RuntimeError("cannot restore validated runtime links")

    async def stop(self, delete: bool):
        if not delete:
            raise RuntimeError("retained environments are disabled")
        if self._autorlbench_stage == "agent" and self._autorlbench_started:
            # The base provider swallows compose shutdown errors; run and verify
            # the stop ourselves before it cleans up its temporary definitions.
            self._autorlbench_stop_receipt.unlink(missing_ok=True)
            result = await self._run_docker_compose_command(
                ["ps", "--all", "--quiet"], check=True, timeout_sec=30,
            )
            identifiers = _container_ids(result.stdout)
            await self._run_docker_compose_command(["stop"], check=True, timeout_sec=120)
            _stopped_services(await self._engine("inspect", *identifiers), identifiers)
            self._autorlbench_stop_receipt.write_text('{"stopped": true}\n')
        try:
            await super().stop(delete=True)
        finally:
            if self._autorlbench_verifier_private is not None:
                self._autorlbench_verifier_private.cleanup()
                self._autorlbench_verifier_private = None


def __getattr__(name: str):
    if name != "GuardedDockerEnvironment":
        raise AttributeError(name)
    from .harbor_broker import InferenceBrokerEnvironmentMixin
    from .harbor_rerun import IsolatedRerunMixin
    from .worker_broker import VerifierWorkerMixin
    base = importlib.import_module("harbor.environments.docker.docker").DockerEnvironment
    guarded = type(name, (IsolatedEnvironment, VerifierWorkerMixin, IsolatedRerunMixin, InferenceBrokerEnvironmentMixin, base), {"__module__": __name__})
    globals()[name] = guarded
    return guarded

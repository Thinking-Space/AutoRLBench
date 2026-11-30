"""Host-owned verifier worker service; the verifier never receives Docker access."""
from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import socket
import socketserver
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid

from ..runtimes import agent_isolation
from ..runtimes.isolated_worker import extract_tree, export_tree, read_header, write_header
from .harbor_rerun import validate_export
from .image_environment import DEFAULT_PATH, image_environment
from .container_io import export_container_tree


SOCKET_DIR = "/run/autorlbench-worker"
MAX_OUTPUT = 16 * 1024 * 1024


def validate_request(request):
    if set(request) != {"version", "command", "targets", "env", "cwd", "timeout", "gpus"} or request["version"] != 1:
        raise ValueError("unsupported worker request")
    command, targets, env = request["command"], request["targets"], request["env"]
    if (not isinstance(command, list) or not command or len(command) > 1024
            or any(not isinstance(item, str) or "\0" in item for item in command)):
        raise ValueError("invalid worker command")
    if not isinstance(targets, list) or not targets or len(targets) > 64 or len(set(targets)) != len(targets):
        raise ValueError("invalid worker inputs")
    for target in targets:
        if not isinstance(target, str) or not (target == "/workspace" or re.fullmatch(r"/inputs/[a-zA-Z0-9_.-]+", target)):
            raise ValueError("invalid worker input destination")
        if ".." in PurePosixPath(target).parts:
            raise ValueError("invalid worker input destination")
    cwd = PurePosixPath(request["cwd"])
    if not cwd.is_absolute() or ".." in cwd.parts or not any(
        cwd.is_relative_to(root) for root in [*targets, "/outputs"]
    ):
        raise ValueError("worker cwd is outside exported inputs")
    if not isinstance(env, dict) or len(env) > 100:
        raise ValueError("invalid worker environment")
    for key, value in env.items():
        if (not isinstance(key, str) or not isinstance(value, str) or "\0" in key + value
                or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key)
                or any(secret in key.upper() for secret in ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "PROXY", "BASE_URL"))
                or key in {"BASH_ENV", "ENV", "LD_PRELOAD", "LD_AUDIT", "PYTHONHOME"}):
            raise ValueError("credentials or unsafe startup environment in worker request")
    if type(request["gpus"]) is not bool or type(request["timeout"]) not in {int, float} or not 0 < request["timeout"] <= 86400:
        raise ValueError("invalid worker resource budget")


def worker_argv(control, request, name, inputs, output, *, image_env=None):
    validate_request(request)
    argv = ["docker", "create", "--name", name, "--network=none", "--ipc=private",
            "--cgroupns=private", "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
            "--user=0:0", "--init", "--restart=no", "--shm-size=32g", "--pids-limit=4096",
            "--log-driver=none", "--no-healthcheck", "--entrypoint=/usr/bin/env", "--workdir=/",
            "--env", "LD_PRELOAD=", "--env", "LD_AUDIT=", "--env", "BASH_ENV=", "--env", "ENV=",
            "--env", "GLIBC_TUNABLES=", "--env", "GCONV_PATH="]
    for key, value in (image_env or {}).items():
        argv += ["--env", f"{key}={value}"]
    if request["gpus"]:
        if not control.get("gpus"):
            raise RuntimeError("worker requested unavailable GPUs")
        argv += ["--gpus", str(control["gpus"])]
    for index, target in enumerate(request["targets"]):
        source = inputs / str(index)
        if "," in str(source):
            raise ValueError("comma in worker bind path")
        argv += ["--mount", f"type=bind,source={source},target={target},readonly"]
    # Image sanitation runs before candidate code, inside this disposable root.
    # Public inputs are read-only. Git baselines needed by a task must be newly
    # created in /outputs by its worker, never transferred from the agent image.
    guard = Path(agent_isolation.__file__).read_text().replace(
        'if __name__ == "__main__":\n    isolate_agent_filesystem()',
        'if __name__ == "__main__":\n    isolate_agent_filesystem(force_frameworks=FRAMEWORKS)',
    )
    runtime_env = {key: value for key, value in (image_env or {}).items()
                   if key in {"PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
                              "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES"}}
    environment = {"PATH": DEFAULT_PATH, **runtime_env,
                   "HOME": "/tmp/worker-home", "TMPDIR": "/tmp/worker-tmp", "LANG": "C.UTF-8",
                   "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                   "TRANSFORMERS_OFFLINE": "1", "WANDB_MODE": "disabled", **request["env"]}
    # Do not allow request variables to affect the trusted bootstrap interpreter.
    script = "set -e\nrm -rf -- /outputs\nmkdir -p /workspace /outputs /tmp/worker-home /tmp/worker-tmp\npython3 -I -c " + shlex.quote(guard) + " || exit 96\n"
    script += "cd " + shlex.quote(request["cwd"]) + "\nexec /usr/bin/env -i "
    script += shlex.join([*(key + "=" + value for key, value in environment.items()), *request["command"]])
    argv += [control["image"], "-i", "PATH=/opt/venv/bin:/opt/conda/bin:/usr/local/bin:/usr/bin:/bin",
             "/bin/bash", "--noprofile", "--norc", "-c", script]
    return argv


def check_container(record, targets):
    actual = record.get("Mounts", [])
    if len(actual) != len(targets) or any(
        item.get("Type") != "bind" or targets.get(item.get("Destination")) != (item.get("Source"), item.get("RW"))
        or item.get("Propagation", "") not in {"", "rprivate"} for item in actual
    ):
        raise RuntimeError("worker has unexpected mounts")
    host = record.get("HostConfig", {})
    if (host.get("NetworkMode") != "none" or host.get("IpcMode") != "private"
            or host.get("Privileged") or host.get("PidMode") or host.get("CapAdd") or host.get("UTSMode")
            or host.get("UsernsMode") == "host" or host.get("CgroupnsMode") != "private"
            or "ALL" not in {str(value).upper() for value in host.get("CapDrop", [])}
            or not any(value in {"no-new-privileges", "no-new-privileges:true"} for value in host.get("SecurityOpt", []))
            or host.get("RestartPolicy", {}).get("Name", "no") not in {"", "no"}
            or host.get("VolumesFrom")):
        raise RuntimeError("worker isolation differs from its requested policy")


def readable_public_inputs(inputs):
    """Make only exported inputs readable to a capability-free container UID.

    The host's enclosing TemporaryDirectory stays 0700. Bind mounts expose each
    child directly; container root with cap-drop=ALL cannot bypass a host user's
    0700/0600 modes, so normalize these explicitly public copies before mounting.
    """
    validate_export(inputs)
    for current, directories, files in os.walk(inputs):
        for name in files:
            path = Path(current) / name
            mode = path.stat().st_mode
            path.chmod(0o755 if mode & 0o111 else 0o644)
        for name in directories:
            (Path(current) / name).chmod(0o755)
    inputs.chmod(0o700)


def collect_outputs(name, output, *, cancelled):
    root = export_container_tree(name, "/outputs", output, cancelled=cancelled)
    for path in root.iterdir():
        path.rename(output / path.name)
    root.rmdir()
    validate_export(output)


def execute_worker(control, request, inputs, output, *, cancelled):
    if cancelled.is_set():
        raise RuntimeError("worker service is shutting down")
    readable_public_inputs(inputs)
    identity, image_env = image_environment(control["image"])
    control = {**control, "image": identity}
    if cancelled.is_set():
        raise RuntimeError("worker service is shutting down")
    name = "autorlbench-worker-" + uuid.uuid4().hex
    def docker(*args, **kwargs):
        return subprocess.run(["docker", *args], check=True, capture_output=True, text=True, timeout=120, **kwargs)
    try:
        subprocess.run(worker_argv(control, request, name, inputs, output, image_env=image_env), check=True,
                       capture_output=True, text=True, timeout=120)
        record = json.loads(docker("inspect", name).stdout)[0]
        targets = {target: (str(inputs / str(index)), False) for index, target in enumerate(request["targets"])}
        check_container(record, targets)
        if cancelled.is_set():
            raise RuntimeError("worker service is shutting down")
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            process = subprocess.Popen(["docker", "start", "--attach", name], stdout=stdout, stderr=stderr)
            deadline = time.monotonic() + request["timeout"]
            reason = None
            try:
                while process.poll() is None:
                    if cancelled.is_set() or time.monotonic() > deadline:
                        reason = "timeout"
                    elif stdout.tell() + stderr.tell() > MAX_OUTPUT:
                        reason = "output_limit"
                    if reason:
                        docker("kill", name)
                        process.wait(timeout=30)
                        break
                    try:
                        process.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if process.poll() is None:
                    docker("kill", name)
                    process.wait(timeout=30)
            state = json.loads(docker("inspect", name).stdout)[0]["State"]
            if state.get("Status") != "exited" or any(state.get(k) is not False for k in ("Running", "Paused", "Restarting")):
                raise RuntimeError("worker shutdown was not confirmed")
            if reason == "timeout":
                raise subprocess.TimeoutExpired(request["command"], request["timeout"])
            code = int(state["ExitCode"])
            if code == 96:
                raise RuntimeError("worker bootstrap isolation failed")
            if reason == "output_limit":
                code = 97
            stdout.seek(0); stderr.seek(0)
            result = {"status": "ok", "returncode": code,
                      "stdout": stdout.read(MAX_OUTPUT // 2).decode(errors="replace"),
                      "stderr": stderr.read(MAX_OUTPUT // 2).decode(errors="replace")}
        collect_outputs(name, output, cancelled=cancelled)
        return result
    finally:
        # Also cleans up when a daemon create succeeded but its response was lost.
        removal = subprocess.run(["docker", "rm", "--force", name], capture_output=True, text=True, timeout=60)
        if removal.returncode and "No such container" not in removal.stderr:
            raise RuntimeError("cannot confirm isolated worker cleanup")


class WorkerServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = False
    def __init__(self, directory, control):
        self.control = control
        self.cancelled = threading.Event()
        self.connections = set()
        self.connection_lock = threading.Lock()
        super().__init__(str(directory / "control.sock"), WorkerHandler)
        (directory / "control.sock").chmod(0o600)

    def process_request(self, request, client_address):
        with self.connection_lock:
            if self.cancelled.is_set():
                request.close()
                return
            self.connections.add(request)
        return super().process_request(request, client_address)

    def close_request(self, request):
        with self.connection_lock:
            self.connections.discard(request)
        return super().close_request(request)

    def cancel(self):
        self.cancelled.set()
        with self.connection_lock:
            for connection in self.connections:
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass


class WorkerHandler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(300)
        try:
            request = read_header(self.rfile)
            validate_request(request)
            with tempfile.TemporaryDirectory(prefix="autorlbench-worker-") as temporary:
                root = Path(temporary)
                inputs, output = root / "inputs", root / "outputs"
                inputs.mkdir(); output.mkdir()
                extract_tree(self.rfile, inputs, allowed_roots={str(i) for i in range(len(request["targets"]))})
                if set(path.name for path in inputs.iterdir()) != {str(i) for i in range(len(request["targets"]))}:
                    raise RuntimeError("worker transfer is missing inputs")
                response = execute_worker(self.server.control, request, inputs, output,
                                          cancelled=self.server.cancelled)
                # Cap protocol header independently of the captured console log.
                response["stdout"] = response["stdout"][-100000:]
                response["stderr"] = response["stderr"][-100000:]
                write_header(self.wfile, response)
                with tarfile.open(fileobj=self.wfile, mode="w|") as archive:
                    export_tree(archive, output, "outputs")
        except subprocess.TimeoutExpired:
            self.respond_error({"status": "timeout"})
        except Exception as error:
            self.respond_error({"status": "error", "error": str(error)[:1000]})

    def respond_error(self, response):
        try:
            write_header(self.wfile, response)
        except (OSError, ValueError):
            pass


class VerifierWorkerMixin:
    """Attach the host service only to the separate trusted verifier container."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._worker_private = self._worker_server = self._worker_thread = None
        if self._autorlbench_stage != "verifier":
            return
        control_path = Path(self.environment_dir) / "autorlbench-rerun.json"
        control = json.loads(control_path.read_text())
        if control["level"] != "solution":
            return
        self._worker_control = control
        self._worker_private = tempfile.TemporaryDirectory(prefix="autorlbench-worker-service-")
        directory = Path(self._worker_private.name)
        overlay = directory / "compose.json"
        overlay.write_text(json.dumps({"services": {"main": {"volumes": [{
            "type": "bind", "source": str(directory), "target": SOCKET_DIR, "read_only": True,
        }]}}}))
        self.extra_docker_compose_paths.append(overlay)

    async def start(self, force_build):
        if self._worker_private:
            self._worker_server = WorkerServer(Path(self._worker_private.name), self._worker_control)
            self._worker_thread = threading.Thread(target=self._worker_server.serve_forever, daemon=True)
            self._worker_thread.start()
        try:
            return await super().start(force_build)
        except BaseException:
            await self._close_worker()
            raise

    async def _close_worker(self):
        import asyncio
        if self._worker_server:
            self._worker_server.cancel()
            await asyncio.to_thread(self._worker_server.shutdown)
            await asyncio.to_thread(self._worker_server.server_close)
            self._worker_thread.join(timeout=5)
            self._worker_server = None
        if self._worker_private:
            self._worker_private.cleanup()
            self._worker_private = None

    async def stop(self, delete):
        try:
            return await super().stop(delete)
        finally:
            await self._close_worker()

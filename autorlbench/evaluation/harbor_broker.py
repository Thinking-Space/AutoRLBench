"""Docker inference transport with no network interfaces in the agent container.

Harbor's custom environment extension owns a separate trusted broker service.
Only a Unix HTTP socket is shared with the agent; the broker's source, endpoint
configuration, processes, credentials and upstream network remain outside it.
The setup network is removed permanently before the first model turn.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path, PurePosixPath
import shlex
import tempfile

from ..runtimes import api_relay
from .image_environment import image_environment


BROKER_SERVICE = "autorlbench-inference"
SOCKET_PATH = "/run/autorlbench-inference/api.sock"
RELAY_BASE = "http://127.0.0.1:18080"
AGENT_CAPABILITIES = {"CHOWN", "DAC_OVERRIDE", "FOWNER", "SETUID", "SETGID", "KILL"}
AGENT_BIND_TARGETS = {"/autorlbench/prepared", "/logs/agent", "/logs/artifacts"}


def _verify_agent_mounts(state: dict, configured_mounts: list[dict]) -> None:
    """Reject hidden image volumes and unexpected host or grading bindings."""
    expected = {}
    for mount in configured_mounts:
        target = str(PurePosixPath(mount.get("target", "")))
        if mount.get("type") != "bind" or target not in AGENT_BIND_TARGETS or target in expected:
            raise RuntimeError("agent has an unreviewed host mount")
        readonly = bool(mount.get("read_only", False))
        if target == "/autorlbench/prepared" and not readonly:
            raise RuntimeError("prepared task inputs must be read-only")
        expected[target] = (str(Path(mount["source"]).resolve()), not readonly)
    actual = state.get("Mounts")
    if not isinstance(actual, list):
        raise RuntimeError("Docker did not report agent mounts")
    seen = set()
    for mount in actual:
        target = mount.get("Destination")
        if target in seen:
            raise RuntimeError("agent has duplicate mount destinations")
        seen.add(target)
        if target == "/run/autorlbench-inference":
            if mount.get("Type") != "volume" or mount.get("RW") is not False:
                raise RuntimeError("inference socket must be a read-only private volume")
        elif target in expected:
            if mount.get("Type") != "bind" or (mount.get("Source"), mount.get("RW")) != expected[target]:
                raise RuntimeError("agent host mount differs from trusted configuration")
        else:
            raise RuntimeError(f"agent has an unreviewed mount at {target!r}")
        if mount.get("Propagation", "") not in {"", "rprivate"}:
            raise RuntimeError("agent mount propagation is not private")
    if seen != {*expected, "/run/autorlbench-inference"}:
        raise RuntimeError("agent is missing a required isolated mount")


def broker_compose(private_dir: Path, image: str) -> dict:
    """No published port, shared PID namespace, host network, or agent secrets."""
    return {
        "services": {
            "main": {
                "networks": ["autorlbench-setup"],
                "ipc": "private",
                "cgroup": "private",
                "cap_drop": ["ALL"],
                "cap_add": sorted(AGENT_CAPABILITIES),
                "security_opt": ["no-new-privileges:true"],
                "volumes": [{"type": "volume", "source": "autorlbench-inference", "target": "/run/autorlbench-inference", "read_only": True}],
                "depends_on": {BROKER_SERVICE: {"condition": "service_healthy"}},
            },
            BROKER_SERVICE: {
                "image": image,
                "user": "0:0",
                "working_dir": "/",
                "entrypoint": ["python3", "-I", "/opt/autorlbench-broker/api_relay.py"],
                "command": ["--unix", SOCKET_PATH, "--config", "/opt/autorlbench-broker/endpoints.json"],
                "networks": ["autorlbench-upstream"],
                "cap_drop": ["ALL"],
                "security_opt": ["no-new-privileges:true"],
                "read_only": True,
                "volumes": [
                    {"type": "volume", "source": "autorlbench-inference", "target": "/run/autorlbench-inference"},
                    {"type": "bind", "source": str(private_dir), "target": "/opt/autorlbench-broker", "read_only": True},
                ],
                "healthcheck": {
                    "test": ["CMD", "python3", "-I", "-c", f"import os; assert os.path.exists({SOCKET_PATH!r})"],
                    "interval": "1s", "timeout": "5s", "retries": 30,
                },
            },
        },
        "networks": {"autorlbench-setup": {}, "autorlbench-upstream": {}},
        "volumes": {"autorlbench-inference": {}},
    }


def relay_command() -> str:
    # The loopback bridge has no special privilege or upstream credentials. Even
    # if the agent replaces it, every Unix-socket request is checked by sidecar.
    source = Path(api_relay.__file__).read_text()
    program = (
        "import threading\n"
        "scope = {'__name__': 'autorlbench_relay'}\n"
        f"exec(compile({source!r}, '<inference-relay>', 'exec'), scope)\n"
        f"scope['start_unix_relay']({SOCKET_PATH!r})\n"
        "threading.Event().wait()\n"
    )
    return "nohup python3 -I -c " + shlex.quote(program) + " </dev/null >/dev/null 2>&1 &"


class InferenceBrokerEnvironmentMixin:
    @property
    def capabilities(self):
        capabilities = super().capabilities
        if self._autorlbench_stage != "agent":
            return capabilities
        return capabilities.model_copy(update={
            "stream": False, "disable_internet": True, "network_allowlist": True,
            "network_allowlist_hostnames": True, "network_allowlist_ipv4_addresses": True,
            "dynamic_network_policy": True,
        })

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._inference_private_dir = None
        self._inference_configured = False
        self._inference_sealed = False
        if self._autorlbench_stage != "agent":
            return
        if self._is_windows_container or tuple(type(self).runtime().engine) != ("docker",):
            raise RuntimeError("fixed inference isolation requires Linux Docker")
        # Explicit networks and physical disconnection replace SNI/hostname
        # filtering. No agent-controlled TLS handshake can widen this boundary.
        self._enable_egress_control = False
        private = tempfile.TemporaryDirectory(prefix="autorlbench-broker-")
        self._inference_private_dir = private
        directory = Path(private.name)
        # A non-root Docker client owns the host tempfile. The capless broker
        # root cannot traverse that owner's 0700 directory when it is mounted.
        # Mount only a readable inner directory; the private outer 0700 parent
        # still prevents other host users from reading the endpoint metadata.
        payload = directory / "broker"
        payload.mkdir(mode=0o755)
        payload.chmod(0o755)
        for name, contents in (("api_relay.py", Path(api_relay.__file__).read_text()),
                               ("endpoints.json", "{}")):
            target = payload / name
            target.write_text(contents)
            target.chmod(0o644)
        overlay = directory / "compose.json"
        self._inference_compose_path = overlay
        overlay.write_text(json.dumps(broker_compose(payload, self.task_env_config.docker_image)))
        self.extra_docker_compose_paths.append(overlay)

    async def start(self, force_build: bool):
        if self._autorlbench_stage != "agent":
            return await super().start(force_build)
        if force_build:
            raise RuntimeError("agent isolation requires a prebuilt inspected image")
        # docker-init and image HEALTHCHECK otherwise retain Config.Env even
        # when a later shell does env -i. Resolve the tag before any process
        # starts and create both services from that same inspected image ID.
        identity, overrides = await asyncio.to_thread(image_environment, self.task_env_config.docker_image)
        document = broker_compose(Path(self._inference_private_dir.name) / "broker", identity)
        main = document["services"]["main"]
        main.update(image=identity, pull_policy="never", environment=overrides,
                    entrypoint=["/bin/sleep"], command=["infinity"],
                    healthcheck={"disable": True})
        document["services"][BROKER_SERVICE].update(pull_policy="never", environment=overrides)
        self._inference_compose_path.write_text(json.dumps(document))
        await super().start(force_build)
        # Harbor's task healthcheck is independent of Docker HEALTHCHECK. Keep
        # its existing pre-agent gate, and run it here after workspace upload
        # as well; a Docker healthcheck would run before that upload and repeat
        # the destructive image sanitation throughout the trial.
        from .harbor_evaluator import _agent_isolation_command
        result = await self.exec(command=_agent_isolation_command(), timeout_sec=300,
                                 env={"BASH_ENV": "", "ENV": "", "PYTHONPATH": "",
                                      "PYTHONHOME": "", "LD_PRELOAD": "", "LD_AUDIT": ""})
        if result.return_code:
            raise RuntimeError("agent image sanitation failed before setup")

    async def _engine(self, *arguments: str) -> str:
        process = await asyncio.create_subprocess_exec(
            *type(self)._engine_cmd(*arguments), stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=60)
        except BaseException:
            process.kill()
            await process.wait()
            raise
        if process.returncode:
            raise RuntimeError(f"Docker inference isolation command failed: {stderr.decode(errors='replace')[-1000:]}")
        return stdout.decode()

    async def _main_inspect(self) -> tuple[str, dict]:
        result = await self._run_docker_compose_command(["ps", "--all", "--quiet", "main"], check=True)
        identifiers = result.stdout.split()
        if len(identifiers) != 1:
            raise RuntimeError("cannot identify exactly one agent container")
        identifier = identifiers[0]
        records = json.loads(await self._engine("inspect", identifier))
        if len(records) != 1 or not records[0].get("State", {}).get("Running"):
            raise RuntimeError("agent container is not running")
        return identifier, records[0]

    async def configure_inference_broker(self, endpoints: dict[str, str], models: dict[str, list[str]]) -> None:
        if self._autorlbench_stage != "agent" or not self._inference_private_dir:
            raise RuntimeError("agent requires the fixed inference broker environment")
        api_relay.validate_endpoints(endpoints)
        if set(models) != set(endpoints) or any(not names or not all(isinstance(name, str) and name for name in names) for names in models.values()):
            raise RuntimeError("broker requires operator-selected models for every endpoint")
        config = {"endpoints": endpoints, "models": models}
        path = Path(self._inference_private_dir.name) / "broker/endpoints.json"
        if self._inference_configured and json.loads(path.read_text()) != config:
            raise RuntimeError("inference endpoints cannot change within a trial")
        path.write_text(json.dumps(config))
        path.chmod(0o644)
        self._inference_configured = True
        result = await self.exec(command=relay_command(), timeout_sec=15)
        if result.return_code:
            raise RuntimeError("failed to start local inference transport")

    async def set_network_policy(self, network_policy):
        # Harbor skips equal policies in BaseEnvironment. A task whose baseline
        # is already no-network must still physically lose its setup interface.
        mode = getattr(network_policy.network_mode, "value", network_policy.network_mode)
        if self._autorlbench_stage == "agent" and mode != "public":
            self.validate_network_policy_support(network_policy)
            await self._apply_network_policy(network_policy)
            self._network_policy = network_policy
            return
        return await super().set_network_policy(network_policy)

    async def _apply_network_policy(self, network_policy):
        if self._autorlbench_stage != "agent":
            return await super()._apply_network_policy(network_policy)
        mode = getattr(network_policy.network_mode, "value", network_policy.network_mode)
        if mode == "public":
            # Harbor restores the baseline after the agent phase. Never reconnect
            # untrusted background children to setup egress during that restore.
            return
        if mode not in {"no-network", "allowlist"} or set(network_policy.allowed_hosts) - {"127.0.0.1", "localhost"}:
            raise RuntimeError("agent network policy must allow only the local inference relay")
        if not self._inference_configured:
            raise RuntimeError("cannot seal an unconfigured inference broker")
        identifier, state = await self._main_inspect()
        for network in state.get("NetworkSettings", {}).get("Networks", {}):
            await self._engine("network", "disconnect", "--force", network, identifier)
        self._inference_sealed = True
        await self.verify_inference_broker()

    async def verify_inference_broker(self) -> None:
        if not self._inference_sealed or not self._inference_configured:
            raise RuntimeError("inference network isolation was not activated")
        _, state = await self._main_inspect()
        if state.get("NetworkSettings", {}).get("Networks") != {}:
            raise RuntimeError("agent container still has a network connection")
        config = state.get("HostConfig", {})
        if config.get("Privileged") or "ALL" not in config.get("CapDrop", []):
            raise RuntimeError("agent retains capabilities to undo network isolation")
        if set(config.get("CapAdd") or []) - AGENT_CAPABILITIES:
            raise RuntimeError("agent has unreviewed extra capabilities")
        if config.get("PidMode") or config.get("IpcMode") not in {None, "", "private"} or config.get("UTSMode"):
            raise RuntimeError("agent shares a host or broker namespace")
        if config.get("UsernsMode") == "host" or config.get("CgroupnsMode") == "host":
            raise RuntimeError("agent shares a host privilege namespace")
        security = set(config.get("SecurityOpt") or [])
        network_mode = str(config.get("NetworkMode", ""))
        if network_mode == "host" or network_mode.startswith(("container:", "service:")) or security != {"no-new-privileges:true"}:
            raise RuntimeError("agent network mode or privilege policy is unsafe")
        if config.get("Devices") or config.get("DeviceCgroupRules") or config.get("VolumesFrom"):
            raise RuntimeError("agent has an unreviewed device or inherited volume")
        if config.get("RestartPolicy", {}).get("Name", "no") not in {"", "no"}:
            raise RuntimeError("agent must not restart after verified shutdown")
        _verify_agent_mounts(state, self._host_mounts)
        # Exclude stale named endpoints, extra interfaces and embedded DNS
        # forwarding, even if the Docker metadata looks isolated.
        probe = (
            "import json, pathlib, socket\n"
            "assert set(p.name for p in pathlib.Path('/sys/class/net').iterdir()) == {'lo'}\n"
            "s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.settimeout(1)\n"
            "s.sendto(bytes.fromhex('123401000001000000000000')+b'\\x03com\\x00\\x00\\x01\\x00\\x01',('127.0.0.11',53))\n"
            "try:\n s.recv(4096); raise RuntimeError('embedded DNS still reachable')\n"
            "except (TimeoutError, ConnectionRefusedError): pass\n"
            "print(json.dumps({'inference_broker_isolation_passed': True}))\n"
        )
        result = await self.exec(command="python3 -I -c " + shlex.quote(probe), timeout_sec=10)
        if result.return_code:
            raise RuntimeError("agent interfaces or DNS remain reachable")

    async def stop(self, delete: bool):
        try:
            return await super().stop(delete)
        finally:
            if self._inference_private_dir:
                self._inference_private_dir.cleanup()

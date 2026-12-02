from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from autorlbench.evaluation.harbor_broker import BROKER_SERVICE, InferenceBrokerEnvironmentMixin, broker_compose


class BrokerComposeTests(unittest.TestCase):
    def test_agent_only_receives_socket_and_broker_is_independent(self):
        private = Path("/private/neutral-broker")
        document = broker_compose(private, "fixture:latest")
        main = document["services"]["main"]
        broker = document["services"][BROKER_SERVICE]
        self.assertNotIn("network_mode", main)
        self.assertEqual(main["cap_drop"], ["ALL"])
        self.assertTrue(main["volumes"][0]["read_only"])
        self.assertFalse(set(main["networks"]) & set(broker["networks"]))
        self.assertNotIn("ports", broker)
        self.assertNotIn("pid", broker)
        self.assertNotIn(str(private), json.dumps(main))
        self.assertIn(str(private), json.dumps(broker))
        self.assertTrue(broker["read_only"])

    def test_nonroot_host_keeps_outer_private_and_mounts_readable_broker_only(self):
        class Base:
            def __init__(self):
                self._autorlbench_stage = "agent"
                self._is_windows_container = False
                self.task_env_config = SimpleNamespace(docker_image="fixture:latest")
                self.extra_docker_compose_paths = []

            @classmethod
            def runtime(cls):
                return SimpleNamespace(engine=("docker",))

        class Environment(InferenceBrokerEnvironmentMixin, Base):
            pass

        # Explicit modes must work even with a restrictive host umask.
        previous = os.umask(0o077)
        try:
            env = Environment()
        finally:
            os.umask(previous)
        self.addCleanup(env._inference_private_dir.cleanup)
        outer = Path(env._inference_private_dir.name)
        payload = outer / "broker"
        document = json.loads(env._inference_compose_path.read_text())
        self.assertEqual(outer.stat().st_mode & 0o777, 0o700)
        self.assertEqual(payload.stat().st_mode & 0o777, 0o755)
        self.assertEqual(sorted(path.name for path in payload.iterdir()), ["api_relay.py", "endpoints.json"])
        for path in payload.iterdir():
            self.assertEqual(path.stat().st_mode & 0o777, 0o644)
        binds = [mount for mount in document["services"][BROKER_SERVICE]["volumes"] if mount["type"] == "bind"]
        self.assertEqual(binds[0]["source"], str(payload))
        self.assertTrue(binds[0]["read_only"])
        self.assertEqual(document["services"][BROKER_SERVICE]["cap_drop"], ["ALL"])
        self.assertNotIn("cap_add", document["services"][BROKER_SERVICE])
        self.assertNotIn(str(outer), json.dumps(document["services"]["main"]))


class DummyBase:
    async def start(self, force_build):
        self.started_document = json.loads(self._inference_compose_path.read_text())
        self.started = True

    async def _apply_network_policy(self, policy):
        self.base_policy = policy


class DummyEnvironment(InferenceBrokerEnvironmentMixin, DummyBase):
    def __init__(self):
        self._autorlbench_stage = "agent"
        self._inference_configured = True
        self._inference_sealed = False
        self._engine = AsyncMock(return_value="")
        self._main_inspect = AsyncMock(return_value=("container", {"NetworkSettings": {"Networks": {"setup": {}}}}))
        self.verify_inference_broker = AsyncMock()


def safe_inspect():
    return {
        "NetworkSettings": {"Networks": {}},
        "HostConfig": {
            "CapDrop": ["ALL"], "CapAdd": [], "IpcMode": "private",
            "SecurityOpt": ["no-new-privileges:true"],
        },
        "Mounts": [
            {"Type": "volume", "Destination": "/run/autorlbench-inference", "RW": False, "Propagation": ""},
            {"Type": "bind", "Destination": "/autorlbench/prepared", "Source": "/private/prepared", "RW": False, "Propagation": "rprivate"},
        ],
    }


class BrokerNetworkTests(unittest.IsolatedAsyncioTestCase):
    async def test_endpoint_updates_remain_in_broker_only_readable_payload(self):
        env = DummyEnvironment()
        env._inference_configured = False
        env.exec = AsyncMock(return_value=SimpleNamespace(return_code=0))
        with tempfile.TemporaryDirectory() as directory:
            env._inference_private_dir = SimpleNamespace(name=directory)
            payload = Path(directory) / "broker"
            payload.mkdir(mode=0o755)
            await env.configure_inference_broker({"openai": "https://example.com/v1"}, {"openai": ["model"]})
            path = payload / "endpoints.json"
            self.assertEqual(path.stat().st_mode & 0o777, 0o644)
            self.assertEqual(json.loads(path.read_text())["models"], {"openai": ["model"]})
            self.assertFalse((Path(directory) / "endpoints.json").exists())

    async def test_start_erases_image_environment_before_processes_and_keeps_task_gate(self):
        env = DummyEnvironment()
        identity = "sha256:" + "a" * 64
        with tempfile.TemporaryDirectory() as directory:
            env._inference_private_dir = SimpleNamespace(name=directory)
            env._inference_compose_path = Path(directory) / "compose.json"
            env.task_env_config = SimpleNamespace(docker_image="fixture:latest",
                                                 env={"AUTORLBENCH_STAGE": "agent"},
                                                 healthcheck=SimpleNamespace(command="trusted task check"))
            env.exec = AsyncMock(return_value=SimpleNamespace(return_code=0))
            with patch("autorlbench.evaluation.harbor_broker.image_environment",
                       return_value=(identity, {"SECRET": "", "PATH": "/usr/bin:/bin"})):
                await env.start(False)
            main = env.started_document["services"]["main"]
            broker = env.started_document["services"][BROKER_SERVICE]
            self.assertEqual(main["image"], identity)
            self.assertEqual(main["environment"]["SECRET"], "")
            self.assertEqual(broker["environment"]["SECRET"], "")
            self.assertEqual(main["pull_policy"], "never")
            self.assertEqual(main["entrypoint"], ["/bin/sleep"])
            self.assertEqual(main["command"], ["infinity"])
            self.assertTrue(main["healthcheck"]["disable"])
            self.assertIn("test", broker["healthcheck"])
            self.assertEqual(env.task_env_config.env["AUTORLBENCH_STAGE"], "agent")
            self.assertEqual(env.task_env_config.healthcheck.command, "trusted task check")
            self.assertIn("isolate_agent_filesystem()", env.exec.await_args.kwargs["command"])

    async def test_start_refuses_uninspected_build_or_failed_sanitation(self):
        env = DummyEnvironment()
        with self.assertRaisesRegex(RuntimeError, "prebuilt inspected"):
            await env.start(True)
        with tempfile.TemporaryDirectory() as directory:
            env._inference_private_dir = SimpleNamespace(name=directory)
            env._inference_compose_path = Path(directory) / "compose.json"
            env.task_env_config = SimpleNamespace(docker_image="fixture:latest")
            env.exec = AsyncMock(return_value=SimpleNamespace(return_code=1))
            with patch("autorlbench.evaluation.harbor_broker.image_environment",
                       return_value=("sha256:" + "a" * 64, {})):
                with self.assertRaisesRegex(RuntimeError, "sanitation failed"):
                    await env.start(False)

    async def test_sealing_disconnects_network_and_never_restores_setup_egress(self):
        env = DummyEnvironment()
        await env._apply_network_policy(SimpleNamespace(network_mode="allowlist", allowed_hosts=["127.0.0.1"]))
        env._engine.assert_awaited_once_with("network", "disconnect", "--force", "setup", "container")
        self.assertTrue(env._inference_sealed)
        env.verify_inference_broker.assert_awaited_once()
        await env._apply_network_policy(SimpleNamespace(network_mode="public", allowed_hosts=[]))
        self.assertEqual(env._engine.await_count, 1)

    async def test_unconfigured_or_extra_destinations_fail_before_disconnect(self):
        env = DummyEnvironment()
        with self.assertRaises(RuntimeError):
            await env._apply_network_policy(SimpleNamespace(network_mode="allowlist", allowed_hosts=["api.example.com"]))
        env._inference_configured = False
        with self.assertRaises(RuntimeError):
            await env._apply_network_policy(SimpleNamespace(network_mode="no-network", allowed_hosts=[]))
        env._engine.assert_not_awaited()

    async def test_verification_rejects_network_or_privilege_metadata(self):
        for networks, config in (({"setup": {}}, {"CapDrop": ["ALL"]}), ({}, {"Privileged": True, "CapDrop": ["ALL"]}), ({}, {"CapDrop": ["NET_RAW"]}), ({}, {"CapDrop": ["ALL"], "CapAdd": ["SYS_ADMIN"]})):
            env = DummyEnvironment()
            env._inference_sealed = True
            env._main_inspect.return_value = ("container", {"NetworkSettings": {"Networks": networks}, "HostConfig": config})
            with self.assertRaises(RuntimeError):
                await InferenceBrokerEnvironmentMixin.verify_inference_broker(env)

    def ready_environment(self, state=None):
        env = DummyEnvironment()
        env._inference_sealed = True
        env._main_inspect.return_value = ("container", state or safe_inspect())
        env._host_mounts = [{"type": "bind", "source": "/private/prepared", "target": "/autorlbench/prepared", "read_only": True}]
        env.exec = AsyncMock(return_value=SimpleNamespace(return_code=0))
        return env

    async def test_safe_mounts_and_private_namespaces_pass(self):
        env = self.ready_environment()
        await InferenceBrokerEnvironmentMixin.verify_inference_broker(env)
        env.exec.assert_awaited_once()

    async def test_shared_namespaces_devices_and_restart_policy_fail_before_probe(self):
        for changed in (
            {"IpcMode": "container:broker"}, {"IpcMode": "host"}, {"PidMode": "container:broker"},
            {"NetworkMode": "container:broker"},
            {"UTSMode": "host"}, {"UsernsMode": "host"}, {"CgroupnsMode": "host"},
            {"SecurityOpt": ["no-new-privileges:true", "seccomp:unconfined"]},
            {"Devices": [{"PathOnHost": "/dev/sda"}]}, {"VolumesFrom": ["grader"]},
            {"RestartPolicy": {"Name": "always"}},
        ):
            with self.subTest(changed=changed):
                state = safe_inspect()
                state["HostConfig"].update(changed)
                env = self.ready_environment(state)
                with self.assertRaises(RuntimeError):
                    await InferenceBrokerEnvironmentMixin.verify_inference_broker(env)
                env.exec.assert_not_awaited()

    async def test_private_and_undeclared_volumes_fail_before_probe(self):
        for target in ("/tests", "/solution", "/autorlbench/environment", "/var/run/docker.sock", "/hidden-image-copy"):
            with self.subTest(target=target):
                state = safe_inspect()
                state["Mounts"].append({"Type": "volume", "Destination": target, "RW": False})
                env = self.ready_environment(state)
                with self.assertRaisesRegex(RuntimeError, "unreviewed mount"):
                    await InferenceBrokerEnvironmentMixin.verify_inference_broker(env)
                env.exec.assert_not_awaited()

    async def test_changed_bind_source_writable_inputs_or_propagation_fail(self):
        for index, changes in ((1, {"Source": "/private/other-task"}), (1, {"RW": True}),
                               (1, {"Propagation": "rshared"}), (0, {"RW": True})):
            with self.subTest(changes=changes):
                state = safe_inspect()
                state["Mounts"][index].update(changes)
                env = self.ready_environment(state)
                with self.assertRaises(RuntimeError):
                    await InferenceBrokerEnvironmentMixin.verify_inference_broker(env)
                env.exec.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()

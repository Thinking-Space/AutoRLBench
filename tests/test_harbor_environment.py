import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from autorlbench.evaluation.harbor_environment import IsolatedEnvironment, guarded_environment_args, restore_runtime_links

CONTAINER_IDS = ("a" * 64, "b" * 64)


def stopped_records():
    return [{"Id": identifier, "State": {"Status": "exited", "Running": False, "Paused": False, "Restarting": False}}
            for identifier in CONTAINER_IDS]


class FakeProvider:
    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs
        self.environment_dir = kwargs["environment_dir"]
        self.task_env_config = kwargs["task_env_config"]
        self.extra_docker_compose_paths = []
        self._run_docker_compose_command = AsyncMock(return_value=SimpleNamespace(stdout="\n".join(CONTAINER_IDS)))
        self._engine = AsyncMock(return_value=json.dumps(stopped_records()))
        self.execution = AsyncMock(return_value=SimpleNamespace(return_code=0))
        self.uploading = AsyncMock()
        self.cleaned = False
        self.started = False

    async def exec(self, *args, **kwargs):
        return await self.execution(*args, **kwargs)

    async def upload_dir(self, *args, **kwargs):
        return await self.uploading(*args, **kwargs)

    async def start(self, force_build):
        self.started = True

    async def stop(self, delete):
        self.cleaned = True


class Environment(IsolatedEnvironment, FakeProvider):
    pass


class HarborEnvironmentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for relative in ("workspace", "autorlbench/prepared", "logs/artifacts"):
            (self.root / "artifacts" / relative).mkdir(parents=True)
        self.identity = "sha256:" + "c" * 64
        patcher = patch("autorlbench.evaluation.harbor_environment.image_environment",
                        return_value=(self.identity, {"PATH": "/usr/bin:/bin", "LD_PRELOAD": "", "LEAKED_ANSWER": ""}))
        self.inspected_image = patcher.start()
        self.addCleanup(patcher.stop)

    def environment(self, stage):
        inputs = self.root / "trusted-inputs"
        inputs.mkdir(exist_ok=True)
        (inputs / "test.sh").write_text("#!/bin/sh\nexit 0\n")
        environment = Environment(task_env_config=SimpleNamespace(env={"AUTORLBENCH_STAGE": stage}, docker_image="base:fixture"),
                           environment_dir=inputs,
                           trial_paths=SimpleNamespace(trial_dir=self.root),
                           auto_mounts=[{"target": "/logs/verifier", "source": "/private/grades"},
                                        {"target": "/logs/agent", "source": "/private/agent"}])
        if stage == "verifier":
            self.addAsyncCleanup(environment.stop, True)
        return environment

    async def test_verifier_clears_image_metadata_before_starting_any_process(self):
        (self.root / "autorlbench-agent-stopped.json").write_text('{"stopped": true}\n')
        verifier = self.environment("verifier")
        await verifier.start(False)
        self.inspected_image.assert_called_once_with("base:fixture")
        self.assertTrue(verifier.started)
        document = json.loads(verifier.extra_docker_compose_paths[-1].read_text())
        main = document["services"]["main"]
        self.assertEqual(main["image"], self.identity)
        self.assertEqual(main["pull_policy"], "never")
        self.assertEqual(main["entrypoint"], ["/bin/sleep"])
        self.assertEqual(main["command"], ["infinity"])
        self.assertEqual(main["healthcheck"], {"disable": True})
        self.assertEqual(main["environment"]["LD_PRELOAD"], "")
        self.assertEqual(main["environment"]["LEAKED_ANSWER"], "")
        self.assertEqual(verifier.task_env_config.env, {"AUTORLBENCH_STAGE": "verifier"})
        private = verifier.extra_docker_compose_paths[-1].parent
        await verifier.stop(True)
        self.assertFalse(private.exists())

    async def test_invalid_artifacts_are_refused_before_verifier_start_or_upload(self):
        (self.root / "autorlbench-agent-stopped.json").write_text('{"stopped": true}\n')
        workspace = self.root / "artifacts/workspace"
        (workspace / "report.md").write_text("submission")
        for kind in ("escape", "result_link", "fifo", "hardlink"):
            with self.subTest(kind=kind):
                target = workspace / "attack"
                if kind == "escape":
                    target.symlink_to("/tests")
                elif kind == "result_link":
                    target = self.root / "artifacts/logs/artifacts/attack"
                    target.symlink_to("/workspace/report.md")
                elif kind == "fifo":
                    os.mkfifo(target)
                else:
                    os.link(workspace / "report.md", target)
                verifier = self.environment("verifier")
                with self.assertRaises(RuntimeError):
                    await verifier.start(False)
                self.assertFalse(verifier.started)
                verifier.uploading.assert_not_awaited()
                target.unlink()
        self.inspected_image.assert_not_called()

    async def test_verifier_requires_inspected_prebuilt_image(self):
        (self.root / "autorlbench-agent-stopped.json").write_text('{"stopped": true}\n')
        verifier = self.environment("verifier")
        with self.assertRaisesRegex(RuntimeError, "prebuilt inspected"):
            await verifier.start(True)
        self.assertFalse(verifier.started)
        self.inspected_image.assert_not_called()

    async def test_grading_logs_never_enter_agent_and_shutdown_is_required(self):
        agent = self.environment("agent")
        self.assertEqual([mount["target"] for mount in agent.kwargs["auto_mounts"]], ["/logs/agent"])
        verifier = self.environment("verifier")
        with self.assertRaisesRegex(RuntimeError, "confirmed agent shutdown"):
            await verifier.start(False)
        await agent.start(False)
        await agent.stop(True)
        await verifier.start(False)
        self.assertTrue(agent.cleaned)
        self.assertEqual(json.loads(agent._autorlbench_stop_receipt.read_text()), {"stopped": True})

    async def test_verifier_installs_trusted_tests_after_confirmed_shutdown(self):
        agent = self.environment("agent")
        verifier = self.environment("verifier")
        with self.assertRaises(RuntimeError):
            await verifier.start(False)
        verifier.uploading.assert_not_awaited()
        await agent.start(False)
        agent.uploading.assert_not_awaited()
        await agent.stop(True)
        await verifier.start(False)
        verifier.uploading.assert_awaited_once_with(
            source_dir=self.root / "trusted-inputs", target_dir="/tests")
        self.assertEqual(verifier.execution.await_args_list[0].kwargs["cwd"], "/")
        self.assertIn("/bin/rm -rf -- /tests", verifier.execution.await_args_list[0].kwargs["command"])
        self.assertIn("test -f /tests/test.sh", verifier.execution.await_args_list[1].kwargs["command"])

    async def test_missing_or_failed_verifier_upload_cannot_start_grading(self):
        agent = self.environment("agent")
        await agent.start(False)
        await agent.stop(True)
        verifier = self.environment("verifier")
        (Path(verifier.environment_dir) / "test.sh").unlink()
        with self.assertRaisesRegex(RuntimeError, "entry point is missing"):
            await verifier.start(False)
        verifier.uploading.assert_not_awaited()
        verifier = self.environment("verifier")
        verifier.execution.return_value.return_code = 1
        with self.assertRaisesRegex(RuntimeError, "initialize"):
            await verifier.start(False)
        verifier.uploading.assert_not_awaited()
        verifier = self.environment("verifier")
        verifier.execution.side_effect = [SimpleNamespace(return_code=0), SimpleNamespace(return_code=1)]
        with self.assertRaisesRegex(RuntimeError, "not installed"):
            await verifier.start(False)

    async def test_harbor_resolver_bundled_image_still_receives_host_tests(self):
        try:
            from harbor.models.task.config import TaskConfig
            from harbor.models.task.paths import TaskPaths
            from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
        except ImportError:
            self.skipTest("Harbor is not installed in this Python environment")
        tests = self.root / "tests"
        tests.mkdir()
        (tests / "test.sh").write_text("#!/bin/sh\nexit 0\n")
        (tests / "docker-compose.yaml").write_text("services:\n  main:\n    working_dir: /workspace\n")
        config = TaskConfig.model_validate({
            "schema_version": "1.4",
            "environment": {"docker_image": "pinned-base:fixture"},
            "verifier": {"environment_mode": "separate", "environment": {
                "docker_image": "pinned-base:fixture", "workdir": "/workspace",
                "env": {"AUTORLBENCH_STAGE": "verifier"}}},
        })
        definition = resolve_verifier_environment_definition(config, TaskPaths(task_dir=self.root))
        self.assertTrue(definition.bundled_tests)
        self.assertEqual(definition.directory, tests.resolve())
        (self.root / "autorlbench-agent-stopped.json").write_text('{"stopped": true}\n')
        verifier = Environment(task_env_config=definition.config, environment_dir=definition.directory,
                               trial_paths=SimpleNamespace(trial_dir=self.root))
        self.addAsyncCleanup(verifier.stop, True)
        await verifier.start(False)
        verifier.uploading.assert_awaited_once_with(source_dir=tests.resolve(), target_dir="/tests")

    async def test_only_validated_runtime_roots_restore_absolute_links_after_upload(self):
        (self.root / "autorlbench-agent-stopped.json").write_text('{"stopped": true}\n')
        workspace = self.root / "artifacts/workspace"
        (workspace / "model").symlink_to("/autorlbench/prepared/model")
        verifier = self.environment("verifier")
        await verifier.start(False)
        self.assertEqual(verifier._autorlbench_runtime_links["/workspace"],
                         [("model", "/autorlbench/prepared/model")])
        count = verifier.execution.await_count
        await verifier.upload_dir(source_dir=workspace, target_dir="/workspace")
        self.assertEqual(verifier.execution.await_count, count + 1)
        self.assertIn("python3 -I -c", verifier.execution.await_args.kwargs["command"])
        await verifier.upload_dir(source_dir=workspace, target_dir="/tests")
        self.assertEqual(verifier.execution.await_count, count + 1)
        verifier.execution.return_value.return_code = 1
        with self.assertRaisesRegex(RuntimeError, "restore validated runtime links"):
            await verifier.upload_dir(source_dir=workspace, target_dir="/workspace")

    def test_harbor_tar_filter_preserves_safe_asset_links_with_guarded_restore(self):
        try:
            from harbor.environments.tar_transfer import copy_via_tar
        except ImportError:
            self.skipTest("Harbor is not installed in this Python environment")
        workspace = self.root / "artifacts/workspace"
        (workspace / "model").symlink_to("/autorlbench/prepared/model")
        copied = self.root / "sanitized"
        self.assertEqual(len(copy_via_tar(workspace, copied)), 1)
        restored = (copied / workspace.name).resolve()
        self.assertFalse((restored / "model").is_symlink())
        restore_runtime_links(restored, [("model", "/autorlbench/prepared/model")])
        self.assertEqual(os.readlink(restored / "model"), "/autorlbench/prepared/model")

    def test_restore_never_follows_parents_or_replaces_existing_objects(self):
        root = (self.root / "artifacts/workspace").resolve()
        (root / "existing").write_text("private")
        (root / "parent").symlink_to(self.root)
        for relative, destination in (("existing", "/autorlbench/prepared/model"),
                                      ("parent/attack", "/workspace/model"),
                                      ("../attack", "/workspace/model"),
                                      ("attack", "/tests/oracle")):
            with self.subTest(relative=relative, destination=destination), self.assertRaises(RuntimeError):
                restore_runtime_links(root, [(relative, destination)])
        self.assertEqual((root / "existing").read_text(), "private")
        self.assertFalse((self.root / "attack").exists())

    async def test_live_container_or_stop_failure_never_authorizes_verifier(self):
        live = stopped_records()
        live[0]["State"].update(Status="running", Running=True)
        for response in (json.dumps(live), RuntimeError("docker failure")):
            agent = self.environment("agent")
            await agent.start(False)
            if isinstance(response, Exception):
                agent._run_docker_compose_command.side_effect = response
            else:
                agent._engine.return_value = response
            with self.assertRaises(RuntimeError):
                await agent.stop(True)
            self.assertFalse(agent._autorlbench_stop_receipt.exists())
            with self.assertRaises(RuntimeError):
                await self.environment("verifier").start(False)

    async def test_missing_or_mismatched_container_proof_never_authorizes_verifier(self):
        for output in ("", "[]", "{}", json.dumps(stopped_records()[:1]),
                       json.dumps([*stopped_records()[:1], {"Id": "c" * 64, "State": stopped_records()[0]["State"]}])):
            with self.subTest(output=output):
                agent = self.environment("agent")
                await agent.start(False)
                agent._engine.return_value = output
                with self.assertRaises(RuntimeError):
                    await agent.stop(True)
                self.assertFalse(agent._autorlbench_stop_receipt.exists())

    async def test_empty_compose_project_is_not_shutdown_proof(self):
        agent = self.environment("agent")
        await agent.start(False)
        agent._run_docker_compose_command.return_value.stdout = ""
        with self.assertRaisesRegex(RuntimeError, "identify every"):
            await agent.stop(True)
        agent._engine.assert_not_awaited()
        self.assertFalse(agent._autorlbench_stop_receipt.exists())

    async def test_paused_or_restarting_container_is_not_stopped(self):
        for flag in ("Paused", "Restarting"):
            with self.subTest(flag=flag):
                agent = self.environment("agent")
                await agent.start(False)
                records = stopped_records()
                records[0]["State"][flag] = True
                agent._engine.return_value = json.dumps(records)
                with self.assertRaisesRegex(RuntimeError, "live or unverified"):
                    await agent.stop(True)
                self.assertFalse(agent._autorlbench_stop_receipt.exists())

    async def test_restarting_an_agent_revokes_its_previous_stop_receipt(self):
        agent = self.environment("agent")
        await agent.start(False)
        await agent.stop(True)
        self.assertTrue(agent._autorlbench_stop_receipt.exists())
        await agent.start(False)
        self.assertFalse(agent._autorlbench_stop_receipt.exists())
        with self.assertRaisesRegex(RuntimeError, "confirmed agent shutdown"):
            await self.environment("verifier").start(False)

    def test_unreviewed_provider_and_import_paths_are_rejected(self):
        for args in (["--env", "daytona"], ["--env=x:Custom"], ["--environment-import-path", "x:Custom"]):
            with self.assertRaises(ValueError):
                guarded_environment_args(args)
        self.assertIn("autorlbench.evaluation.harbor_environment:GuardedDockerEnvironment", guarded_environment_args([]))

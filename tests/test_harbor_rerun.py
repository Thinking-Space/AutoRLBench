import asyncio
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from autorlbench.evaluation.harbor_rerun import IsolatedRerunMixin, artifact_path, run_isolated, rerun_argv, validate_export


def control():
    return {"level": "solution", "image": "fixture@sha256:" + "a" * 64, "gpus": 0,
            "env": {}, "spec": {"command": "python3 train.py", "env": {},
                                 "timeout_s": 60, "log_roots": ["experiment_logs"]}}


class RerunTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.trial = Path(temporary.name)
        for relative in ("workspace", "autorlbench/prepared", "logs/artifacts"):
            (self.trial / "artifacts" / relative).mkdir(parents=True)
        (self.trial / "artifacts/workspace/report.md").write_text("submission")
        self.calls = []
        image = patch("autorlbench.evaluation.harbor_rerun.image_environment",
                      return_value=("sha256:" + "b" * 64,
                                    {"TASK_SECRET": "", "LD_LIBRARY_PATH": "/usr/local/cuda/lib64"}))
        image.start()
        self.addCleanup(image.stop)
        imports = patch("autorlbench.evaluation.harbor_rerun.import_runtime_inputs")
        self.imports = imports.start()
        self.addCleanup(imports.stop)
        def export(name, source, destination, **kwargs):
            self.calls.append(["docker", "cp", name + ":" + source, "-"])
            results = destination / "artifacts"
            results.mkdir()
            (results / "experiment_logs").mkdir()
            (results / "experiment_logs/fresh.json").write_text("fresh")
            (results / "not-exported").write_text("discard")
            return results
        exports = patch("autorlbench.evaluation.harbor_rerun.export_container_tree", side_effect=export)
        self.exports = exports.start()
        self.addCleanup(exports.stop)

    def docker(self, argv, **kwargs):
        self.calls.append(argv)
        if argv[1] == "create":
            mounts = []
            for index, arg in enumerate(argv):
                if arg == "--mount":
                    fields = dict(item.split("=", 1) for item in argv[index + 1].split(",") if "=" in item)
                    mounts.append({"Type": "bind", "Destination": fields["target"], "Source": fields["source"], "RW": "readonly" not in argv[index + 1]})
            self.record = {"Mounts": mounts,
                           "HostConfig": {"NetworkMode": "none", "IpcMode": "private", "CgroupnsMode": "private", "CapDrop": ["ALL"], "SecurityOpt": ["no-new-privileges"]},
                           "State": {"Running": False, "Paused": False, "Restarting": False, "Status": "exited", "ExitCode": 0}}
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps([self.record]) if argv[1] == "inspect" else "")

    def test_only_declared_fresh_outputs_return_after_container_removed(self):
        old = self.trial / "artifacts/logs/artifacts/experiment_logs"
        old.mkdir()
        (old / "stale.json").write_text("stale")
        process = Mock()
        process.poll.return_value = 0
        with patch("autorlbench.evaluation.harbor_rerun.subprocess.run", side_effect=self.docker), patch("autorlbench.evaluation.harbor_rerun.subprocess.Popen", return_value=process):
            self.assertEqual(run_isolated(control(), self.trial), 0)
        self.assertEqual((old / "fresh.json").read_text(), "fresh")
        self.assertFalse((old / "stale.json").exists())
        self.assertFalse((old.parent / "not-exported").exists())
        self.assertEqual(self.calls[-1][1:3], ["rm", "--force"])
        created = next(argv for argv in self.calls if argv[1] == "create")
        self.assertIn("sha256:" + "b" * 64, created)
        self.assertIn("TASK_SECRET=", created)
        self.assertIn("LD_LIBRARY_PATH=/usr/local/cuda/lib64", created)
        self.assertIn("--no-healthcheck", created)
        self.assertNotIn("--mount", created)
        self.imports.assert_called_once()
        self.exports.assert_called_once()
        self.assertEqual((self.trial / "artifacts/workspace/report.md").read_text(), "submission")

    def test_timeout_never_becomes_passing_even_if_container_reports_zero(self):
        process = Mock()
        process.poll.side_effect = [None, 0]
        with patch("autorlbench.evaluation.harbor_rerun.subprocess.run", side_effect=self.docker), patch("autorlbench.evaluation.harbor_rerun.subprocess.Popen", return_value=process), patch("autorlbench.evaluation.harbor_rerun.time.monotonic", side_effect=[0, 100]):
            self.assertEqual(run_isolated(control(), self.trial), 124)
        self.assertTrue(any(argv[1] == "kill" for argv in self.calls))

    def test_cancelled_run_never_creates_container(self):
        event = threading.Event()
        event.set()
        with patch("autorlbench.evaluation.harbor_rerun.subprocess.run") as run:
            self.assertEqual(run_isolated(control(), self.trial, event), 124)
        run.assert_not_called()

    def test_missing_shutdown_proof_never_exports_results(self):
        def docker(argv, **kwargs):
            result = self.docker(argv, **kwargs)
            if argv[1] == "inspect":
                self.record["State"].pop("Paused", None)
                result.stdout = json.dumps([self.record])
            return result
        process = Mock()
        process.poll.return_value = 0
        with patch("autorlbench.evaluation.harbor_rerun.subprocess.run", side_effect=docker), patch("autorlbench.evaluation.harbor_rerun.subprocess.Popen", return_value=process):
            with self.assertRaisesRegex(RuntimeError, "shutdown is not confirmed"):
                run_isolated(control(), self.trial)
        self.assertEqual(self.calls[-1][1:3], ["rm", "--force"])
        self.assertFalse((self.trial / "artifacts/logs/artifacts/experiment_logs").exists())

    def test_unexpected_image_mounts_never_start_training(self):
        def docker(argv, **kwargs):
            result = self.docker(argv, **kwargs)
            if argv[1] == "inspect":
                self.record["Mounts"].append({"Type": "volume", "Destination": "/tests"})
                result.stdout = json.dumps([self.record])
            return result
        with patch("autorlbench.evaluation.harbor_rerun.subprocess.run", side_effect=docker), patch("autorlbench.evaluation.harbor_rerun.subprocess.Popen") as start:
            with self.assertRaisesRegex(RuntimeError, "unexpected mounts"):
                run_isolated(control(), self.trial)
        start.assert_not_called()
        self.imports.assert_not_called()
        self.exports.assert_not_called()
        self.assertEqual(self.calls[-1][1:3], ["rm", "--force"])

    def test_invalid_outputs_fail_before_start(self):
        for values in (["../oracle"], ["/tests"], ["."], ["logs", "logs/nested"]):
            spec = control()
            spec["spec"]["log_roots"] = values
            with self.subTest(values=values), patch("autorlbench.evaluation.harbor_rerun.subprocess.run") as run:
                with self.assertRaises(RuntimeError):
                    run_isolated(spec, self.trial)
                run.assert_not_called()

    def test_artifact_ancestor_link_is_rejected(self):
        (self.trial / "artifacts/logs/artifacts").rmdir()
        (self.trial / "artifacts/logs").rmdir()
        (self.trial / "outside").mkdir()
        (self.trial / "artifacts/logs").symlink_to(self.trial / "outside")
        with self.assertRaisesRegex(RuntimeError, "ancestor"):
            artifact_path(self.trial, "logs/artifacts")

    def test_output_links_and_hardlinks_are_rejected(self):
        output = self.trial / "artifacts/logs/artifacts"
        (output / "link").symlink_to("/tests/oracle")
        with self.assertRaisesRegex(RuntimeError, "symlink"):
            validate_export(output)
        (output / "link").unlink()
        os.link(self.trial / "artifacts/workspace/report.md", output / "shared")
        with self.assertRaisesRegex(RuntimeError, "hardlinks"):
            validate_export(output)

    def test_rerun_configuration_has_no_tests_or_network_and_scrubs_all_frameworks(self):
        argv = rerun_argv(control(), "fixture", Path("/input"), Path("/prepared"), Path("/output"))
        self.assertIn("--network=none", argv)
        self.assertIn("--cap-drop=ALL", argv)
        self.assertIn("--init", argv)
        self.assertNotIn("--mount", argv)
        self.assertIn("force_frameworks=FRAMEWORKS", argv[-1])
        self.assertNotIn("target=/tests", " ".join(argv))
        spec = control()
        spec["env"]["OPENAI_API_KEY"] = "secret"
        with self.assertRaisesRegex(RuntimeError, "credentials"):
            rerun_argv(spec, "fixture", Path("/input"), Path("/prepared"), Path("/output"))


class Provider:
    async def exec(self, command, **kwargs):
        self.executed.append((command, kwargs))
        return SimpleNamespace(return_code=0)


class Environment(IsolatedRerunMixin, Provider):
    pass


class RerunMixinTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_waits_for_worker_cleanup_before_propagating(self):
        with tempfile.TemporaryDirectory() as temporary:
            trial = Path(temporary)
            tests = trial / "tests"
            tests.mkdir()
            (tests / "autorlbench-rerun.json").write_text(json.dumps(control()))
            for relative in ("workspace", "autorlbench/prepared", "logs/artifacts"):
                (trial / "artifacts" / relative).mkdir(parents=True)
            env = Environment()
            env._autorlbench_stage = "verifier"
            env.environment_dir = tests
            env.trial_paths = SimpleNamespace(trial_dir=trial)
            env.executed = []
            env.upload_dir = AsyncMock()
            started, stopped = threading.Event(), threading.Event()
            def worker(control, trial, cancelled):
                started.set()
                if not cancelled.wait(timeout=5):
                    raise RuntimeError("test cancellation not delivered")
                stopped.set()
                return 124
            with patch("autorlbench.evaluation.harbor_rerun.run_isolated", side_effect=worker):
                task = asyncio.create_task(env.exec("grade", env={"AUTORLBENCH_STAGE": "verifier"}))
                self.assertTrue(await asyncio.to_thread(started.wait, 5))
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            self.assertTrue(stopped.is_set())
            self.assertEqual(env.executed, [])
            env.upload_dir.assert_not_awaited()

    async def test_restored_verifier_receives_fresh_outputs_and_host_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            trial = Path(temporary)
            tests = trial / "tests"
            tests.mkdir()
            (tests / "autorlbench-rerun.json").write_text(json.dumps(control()))
            for relative in ("workspace", "autorlbench/prepared", "logs/artifacts"):
                (trial / "artifacts" / relative).mkdir(parents=True)
            env = Environment()
            env._autorlbench_stage = "verifier"
            env.environment_dir = tests
            env.trial_paths = SimpleNamespace(trial_dir=trial)
            env.executed = []
            env.upload_dir = AsyncMock()
            with patch("autorlbench.evaluation.harbor_rerun.run_isolated", return_value=7) as run:
                await env.exec("grade", env={"AUTORLBENCH_STAGE": "verifier", "PYTHONPATH": "/workspace"})
            run.assert_called_once()
            env.upload_dir.assert_awaited_once_with(trial / "artifacts/logs/artifacts", "/logs/artifacts")
            self.assertIn("rm -rf", env.executed[0][0])
            kwargs = env.executed[-1][1]
            self.assertEqual(kwargs["env"]["AUTORLBENCH_RERUN_EXIT_CODE"], "7")
            self.assertEqual(kwargs["env"]["PYTHONPATH"], "")
            self.assertEqual(kwargs["cwd"], "/tests")

    async def test_helper_calls_also_clear_python_and_shell_injection(self):
        env = Environment()
        env._autorlbench_stage = "verifier"
        env.executed = []
        await env.exec("helper")
        self.assertEqual(env.executed[-1][1]["env"]["BASH_ENV"], "")
        self.assertEqual(env.executed[-1][1]["env"]["PYTHONPATH"], "")


if __name__ == "__main__":
    unittest.main()

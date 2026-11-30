from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from autorlbench.runtimes.agent_isolation import isolate_agent_filesystem, verify_agent_filesystem
from autorlbench.evaluation.harbor_evaluator import _agent_isolation_command


class AgentFilesystemIsolationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "workspace").mkdir()

    def write(self, relative, content="secret"):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def test_comparison_copies_and_histories_are_removed_but_runtime_survives(self):
        for framework in ("slime", "miles", "areal", "trl", "verl"):
            self.write(f"workspace/vendor/{framework}/__init__.py", "buggy = True")
            self.write(f"root/{framework}/{framework}/__init__.py", "buggy = False")
            self.write(f"opt/venv/lib/site-packages/{framework}/__init__.py", "buggy = False")
        self.write("AReaL/areal/trainer.py")
        self.write("root/Megatron-LM/megatron/__init__.py", "runtime = True")
        self.write("root/Megatron-LM/.git/objects/history")
        self.write("workspace/.git/objects/answer")
        self.write("root/.cache/pip/upstream.whl")
        self.write("root/.bash_history")
        self.write("tests/oracle.md")
        self.write("solution/fix.diff")
        self.write("autorlbench/environment/source_manifest.json")
        self.write("autorlbench/prepared/pysite/math_verify/__init__.py", "runtime = True")

        isolate_agent_filesystem(self.root)
        isolate_agent_filesystem(self.root)  # Repeated healthchecks remain safe.

        for framework in ("slime", "miles", "areal", "trl", "verl"):
            self.assertFalse((self.root / "root" / framework).exists())
            self.assertFalse((self.root / "opt/venv/lib/site-packages" / framework).exists())
            self.assertEqual((self.root / f"workspace/vendor/{framework}/__init__.py").read_text(), "buggy = True")
        for relative in ("AReaL", "tests", "solution", "autorlbench/environment", "workspace/.git", "root/Megatron-LM/.git", "root/.cache/pip", "root/.bash_history"):
            self.assertFalse((self.root / relative).exists(), relative)
        self.assertTrue((self.root / "root/Megatron-LM/megatron/__init__.py").is_file())
        self.assertTrue((self.root / "autorlbench/prepared/pysite/math_verify/__init__.py").is_file())

    def test_read_only_inputs_fail_closed_when_they_contain_history(self):
        self.write("autorlbench/prepared/pysite/pkg/.git/HEAD")
        with self.assertRaisesRegex(RuntimeError, "repository history"):
            isolate_agent_filesystem(self.root)

    def test_prepared_comparison_wheel_is_rejected_without_deleting_it(self):
        self.write("workspace/trl/__init__.py", "buggy = True")
        archive = self.root / "autorlbench/prepared/upstream.whl"
        archive.parent.mkdir(parents=True)
        with zipfile.ZipFile(archive, "w") as output:
            output.writestr("trl/trainer/grpo_trainer.py", "upstream = True")
        with self.assertRaisesRegex(RuntimeError, "private comparison sources in prepared"):
            isolate_agent_filesystem(self.root)
        self.assertTrue(archive.exists())

    def test_prepared_renamed_source_copy_is_rejected(self):
        for name, content in (("one.py", "alpha = 1\n" * 50), ("two.py", "beta = 2\n" * 50)):
            self.write("workspace/custom/" + name, content)
            self.write("autorlbench/prepared/reference/" + name, content)
        with self.assertRaisesRegex(RuntimeError, "private comparison sources in prepared"):
            verify_agent_filesystem(self.root)

    def test_shared_truth_cache_cannot_be_exposed(self):
        self.write("autorlbench/datasets/other-task/dirty_manifest.jsonl")
        with self.assertRaisesRegex(RuntimeError, "shared cache"):
            isolate_agent_filesystem(self.root)

    def test_post_install_check_rejects_reintroduced_baseline_without_mutation(self):
        self.write("workspace/miles/__init__.py")
        isolate_agent_filesystem(self.root)
        baseline = self.write("root/miles/miles/__init__.py")
        with self.assertRaisesRegex(RuntimeError, "private image|comparison copy"):
            verify_agent_filesystem(self.root)
        self.assertTrue(baseline.is_file())

    def test_renamed_sources_archives_and_image_metadata_are_removed(self):
        for name, content in (("one.py", "alpha = 1\n" * 50), ("two.py", "beta = 2\n" * 50)):
            self.write("workspace/custom/" + name, content)
            self.write("opt/renamed/" + name, content)
        archive = self.root / "opt/upstream.zip"
        with zipfile.ZipFile(archive, "w") as output:
            for name in ("one.py", "two.py"):
                output.write(self.root / "workspace/custom" / name, "another-name/" + name)
        self.write("etc/autorlbench-build.json", '{"task": "answer"}')
        self.write("etc/autorlbench-image-path", "/opt/venv/bin:/usr/bin")
        isolate_agent_filesystem(self.root)
        self.assertFalse((self.root / "opt/renamed").exists())
        self.assertFalse(archive.exists())
        self.assertFalse((self.root / "etc/autorlbench-build.json").exists())
        self.assertTrue((self.root / "etc/autorlbench-image-path").is_file())
        self.assertTrue((self.root / "workspace/custom/one.py").is_file())

    def test_image_path_metadata_must_be_only_search_directories(self):
        self.write("etc/autorlbench-image-path", "staged_defect: restore optimizer")
        with self.assertRaisesRegex(RuntimeError, "image PATH"):
            isolate_agent_filesystem(self.root)

    def test_compiled_command_is_self_contained_and_uses_isolated_python(self):
        import shlex
        command = shlex.split(_agent_isolation_command())
        self.assertEqual(command[:3], ["python3", "-I", "-c"])
        compile(command[3], "<agent-healthcheck>", "exec")


if __name__ == "__main__":
    unittest.main()

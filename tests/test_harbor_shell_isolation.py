import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from autorlbench.core.harbor_types import HarborEvaluationConfig
from autorlbench.evaluation.harbor_evaluator import HarborShell
from test_harbor_evaluator import create_task


class HarborShellIsolationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.task = create_task(self.root)
        self.session = self.root / "sessions" / "session-example"
        self.workspace = self.session / "runtime" / "workspace"
        self.prepared = self.session / "runtime" / "prepared"
        self.workspace.mkdir(parents=True)
        self.prepared.mkdir()
        self.state_path = self.session / HarborShell._STATE_FILE
        self.state = {
            "version": HarborShell._STATE_VERSION,
            "task_id": self.task.name,
            "task_root": str(self.task.resolve()),
            "evaluation_level": "issue",
            "workspace": str(self.workspace),
            "prepared": str(self.prepared),
        }
        self.write_state()

    def write_state(self):
        self.state_path.write_text(json.dumps(self.state))

    def launch(self):
        HarborShell().shell(self.task, HarborEvaluationConfig(evaluation_level="issue"), self.session)

    def test_default_session_is_random_and_reuses_only_matching_host_state(self):
        parent = self.root / "sessions"
        self.assertEqual(HarborShell.default_workspace_dir(self.task, "issue", parent), self.session.resolve())
        first = HarborShell.default_workspace_dir(self.task, "solution", parent)
        second = HarborShell.default_workspace_dir(self.task, "solution", parent)
        self.assertNotEqual(first, second)
        self.assertNotIn(self.task.name, str(first))
        self.assertNotIn(hashlib.sha256(self.task.name.encode()).hexdigest()[:8], str(first))

    def test_other_task_legacy_state_and_outside_mounts_cannot_launch(self):
        for key, value in (("task_id", "another-task"), ("version", 1),
                           ("evaluation_level", "solution"), ("workspace", str(self.root))):
            with self.subTest(key=key), patch("os.execvp") as execute:
                original = self.state[key]
                self.state[key] = value
                self.write_state()
                with self.assertRaises(ValueError):
                    self.launch()
                execute.assert_not_called()
                self.state[key] = original

    def test_reused_oracle_and_escaping_link_are_rejected(self):
        for name in ("source_manifest.json", "cached.pyc", "run.wandb", "outside"):
            with self.subTest(name=name), patch("os.execvp") as execute:
                path = self.workspace / name
                if name == "outside":
                    path.symlink_to(self.task / "evaluations/issue/oracle.md")
                else:
                    path.write_text("private")
                with self.assertRaises(ValueError):
                    self.launch()
                execute.assert_not_called()
                path.unlink()

    def test_matching_clean_session_can_launch_offline(self):
        with patch("os.execvp") as execute:
            self.launch()
        self.assertIn("--network=none", execute.call_args.args[1])


if __name__ == "__main__":
    unittest.main()

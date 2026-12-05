"""Regression checks for private task inputs and the prepare-to-agent boundary."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from autorlbench.tasks import load_task_package
from autorlbench.tasks.staging import stage_prepare_environment
from autorlbench.tasks.runtime_inputs import finalize_runtime_inputs, RUNTIME_TIMESTAMP_NS
from test_environment_plan import create_task, FIXTURE_REF


class PrivateTaskInputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.task = create_task(
            self.root, f'[environment]\nimage = "{FIXTURE_REF}"\n',
            prepare='#!/bin/bash\nexit 0\n',
        )

    def test_private_prepare_inputs_are_available_without_copying_the_oracle(self):
        private = self.task / "evaluations/issue/verifier/prepare"
        private.mkdir(parents=True)
        (private / "selection.json").write_text('{"selected": [1, 7]}')
        (private.parent / "gold.yaml").write_text("root_cause: secret")
        staged = stage_prepare_environment(self.task, self.root / "staged")
        self.assertTrue((staged / "prepare.sh").is_file())
        self.assertEqual(json.loads((staged / "private/selection.json").read_text()), {"selected": [1, 7]})
        self.assertFalse((staged / "gold.yaml").exists())
        self.assertFalse((staged / "private/gold.yaml").exists())
        self.assertFalse((self.task / "environment/private").exists())

    def test_known_author_metadata_is_rejected_even_in_non_strict_mode(self):
        for location in ("workspace/source_manifest.json", "environment/dirty_manifest.jsonl",
                         "workspace/gold.yaml", "environment/repair.patch", "workspace/ground_truth.json"):
            with self.subTest(location=location):
                path = self.task / location
                path.write_text("secret")
                report = load_task_package(self.task, strict=False).report
                self.assertTrue(any(i.path == location and i.severity == "error" for i in report.issues))
                path.unlink()

    def test_history_and_links_outside_workspace_are_rejected(self):
        (self.task / "workspace/.git").mkdir()
        (self.task / "workspace/leak").symlink_to("../verifier")
        issues = load_task_package(self.task).report.issues
        errors = {i.path for i in issues if i.severity == "error"}
        self.assertIn("workspace/.git", errors)
        self.assertIn("workspace/leak", errors)

    def test_prepare_header_cannot_encode_diagnosis(self):
        (self.task / "environment/prepare.sh").write_text(f"#!/bin/bash\n# {self.task.name}: prepare\n")
        issues = load_task_package(self.task).report.issues
        self.assertTrue(any(i.path == "environment/prepare.sh" and i.severity == "error" for i in issues))

    def test_taco_truth_remains_private_for_both_evaluation_levels(self):
        task = Path(__file__).resolve().parents[1] / "tasks/data/verl_taco_wrong_expected_output"
        staged = stage_prepare_environment(task, self.root / "taco-stage")
        truth = staged / "private/selection/dirty_manifest.jsonl"
        self.assertEqual(len(truth.read_text().splitlines()), 552)
        self.assertTrue((staged / "private/assemble_dataset.py").is_file())
        self.assertFalse((task / "environment/selection").exists())
        self.assertNotIn("corrected_output", (task / "environment/prepare.sh").read_text())

    def test_prepare_exports_strip_history_and_reject_private_files(self):
        workspace = self.task / "workspace"
        prepared = self.root / "prepared"
        history = prepared / "dependency/.git/objects"
        history.mkdir(parents=True)
        (history / "answer").write_text("upstream repair")
        (workspace / "dependency").symlink_to(prepared / "dependency")
        finalize_runtime_inputs(workspace, prepared)
        self.assertFalse(history.exists())
        (prepared / "dirty_manifest.jsonl").write_text("secret")
        with self.assertRaisesRegex(RuntimeError, "private author artifact"):
            finalize_runtime_inputs(workspace, prepared)

    def test_prepared_environment_is_neutralized_before_agent_mount(self):
        prepared = self.root / "prepared"
        prepared.mkdir()
        (prepared / "env").write_text(
            "PYTHONPATH=/workspace/src\n"
            "HF_HOME=/autorlbench/models\n"
            "EXPERIMENT_NAME=staged_defect\n"
            "CACHE_ROOT=/user/linjiayin/runtime-assets/private-task\n"
            "ORACLE_PATH=/workspace/evaluations/solution\n"
        )
        finalize_runtime_inputs(self.task / "workspace", prepared)
        self.assertEqual((prepared / "env").read_text(),
                         "PYTHONPATH=/workspace/src\nHF_HOME=/autorlbench/models\n")

    def test_prepare_cannot_link_an_agent_to_private_inputs(self):
        prepared = self.root / "prepared"
        prepared.mkdir()
        (prepared / "escape").symlink_to(self.task / "verifier")
        with self.assertRaisesRegex(RuntimeError, "escapes exported inputs"):
            finalize_runtime_inputs(self.task / "workspace", prepared)

    def test_exported_links_cannot_reveal_host_task_names(self):
        workspace = self.task / "workspace"
        prepared = self.root / "private-task-name/prepared"
        prepared.mkdir(parents=True)
        (prepared / "weights").write_text("weights")
        (workspace / "source.py").write_text("code")
        (workspace / "same-tree").symlink_to(workspace / "source.py")
        (workspace / "weights").symlink_to(prepared / "weights")
        (workspace / "chain").symlink_to(workspace / "weights")
        (prepared / "source").symlink_to(workspace / "source.py")
        finalize_runtime_inputs(workspace, prepared)
        self.assertEqual(os.readlink(workspace / "same-tree"), "source.py")
        self.assertEqual(os.readlink(workspace / "weights"), "/autorlbench/prepared/weights")
        self.assertEqual(os.readlink(workspace / "chain"), "/autorlbench/prepared/weights")
        self.assertEqual(os.readlink(prepared / "source"), "/workspace/source.py")
        finalize_runtime_inputs(workspace, prepared)
        self.assertEqual(os.readlink(workspace / "weights"), "/autorlbench/prepared/weights")

    def test_stage_root_symlink_cannot_import_private_tree(self):
        workspace = self.task / "workspace"
        shutil.rmtree(workspace)
        workspace.symlink_to(self.task / "evaluations/issue/verifier", target_is_directory=True)
        issues = load_task_package(self.task).report.issues
        self.assertTrue(any(i.path == "workspace" and i.severity == "error" for i in issues))

    def test_agent_writes_cannot_poison_cached_or_prepared_inodes(self):
        prepared = self.root / "prepared"
        prepared.mkdir()
        cached = self.root / "cached-model"
        cached.write_text("original weights")
        exported = self.task / "workspace/model"
        os.link(cached, exported)
        os.link(cached, prepared / "model")
        finalize_runtime_inputs(self.task / "workspace", prepared)
        exported.write_text("agent writes")
        self.assertEqual(cached.read_text(), "original weights")
        self.assertEqual((prepared / "model").read_text(), "original weights")

    def test_raw_evidence_and_stale_bytecode_cannot_cross_prepare_boundary(self):
        workspace = self.task / "workspace"
        prepared = self.root / "prepared"
        prepared.mkdir()
        for root in (workspace, prepared):
            (root / "__pycache__").mkdir()
            (root / "__pycache__/trainer.cpython-312.pyc").write_bytes(b"upstream bytecode")
            (root / "legacy.pyo").write_bytes(b"old bytecode")
            (root / "run.WANDB").write_bytes(b"gsm8k_normalization_seed42")
            (root / "metrics.json").write_text('{"reward": 0.5}')
        finalize_runtime_inputs(workspace, prepared)
        for root in (workspace, prepared):
            self.assertFalse((root / "__pycache__").exists())
            self.assertFalse((root / "legacy.pyo").exists())
            self.assertFalse((root / "run.WANDB").exists())
            self.assertEqual((root / "metrics.json").read_text(), '{"reward": 0.5}')

    def test_source_mtimes_are_uniform_without_changing_cache_or_code(self):
        workspace = self.task / "workspace"
        prepared = self.root / "prepared"
        prepared.mkdir()
        baseline = workspace / "original.py"
        edited = workspace / "edited.py"
        baseline.write_text("value = 1\n")
        edited.write_text("value = 2\n")
        os.utime(baseline, (100, 100))
        os.utime(edited, (200, 200))
        cached = self.root / "cached"
        cached.write_text("weights")
        os.utime(cached, (300, 300))
        os.link(cached, prepared / "weights")
        finalize_runtime_inputs(workspace, prepared)
        for path in (workspace, prepared, baseline, edited, prepared / "weights"):
            self.assertEqual(path.stat().st_mtime_ns, RUNTIME_TIMESTAMP_NS)
        self.assertEqual(cached.stat().st_mtime_ns, 300_000000000)
        self.assertEqual(baseline.read_text(), "value = 1\n")
        self.assertEqual(edited.read_text(), "value = 2\n")

    def test_packaging_rejects_raw_wandb_and_bytecode(self):
        for name in ("run.wandb", "old.pyc", "old.pyo"):
            with self.subTest(name=name):
                path = self.task / "workspace" / name
                path.write_bytes(b"private metadata")
                report = load_task_package(self.task, strict=False).report
                self.assertTrue(any(i.path == f"workspace/{name}" and i.severity == "error"
                                    for i in report.issues))
                path.unlink()


if __name__ == "__main__":
    unittest.main()

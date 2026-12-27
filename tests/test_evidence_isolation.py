"""Check public training observations against provenance for shipped tasks."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from autorlbench.core.harbor_types import HarborEvaluationConfig, HarborTaskUnit
from autorlbench.evaluation.harbor_evaluator import HarborTaskMaterializer
from autorlbench.tasks import load_task_package


TASKS = Path(__file__).resolve().parents[1] / "tasks"


class EvidenceIsolationTests(unittest.TestCase):
    def test_training_log_only_changes_the_recorded_path(self):
        task = TASKS / "reward/trl_grpo_tool_reward_mask_logprob"
        manifest = task / "evaluations/issue/verifier/provenance/source_manifest.json"
        entries = {row["path"]: row for row in json.loads(manifest.read_text())["sanitized_files"]}
        row = entries["workspace/outputs/run_default/train.log"]
        public = (task / row["path"]).read_bytes()
        self.assertEqual(hashlib.sha256(public).hexdigest(), row["sha256_after"])
        self.assertEqual(public.count(b"/workspace/train.py"), 1)
        original = public.replace(b"/workspace/train.py", b"/w/train.py")
        self.assertEqual(hashlib.sha256(original).hexdigest(), row["sha256_before"])

    def test_agent_views_keep_public_metrics_and_exclude_original_wandb_streams(self):
        task = TASKS / "algorithm/trl_grpo_countdown_objective_normalization"
        package = load_task_package(task)
        provenance = task / "evaluations/issue/verifier/provenance"
        files = json.loads((provenance / "runtime_evidence_migration.json").read_text())["files"]
        self.assertTrue(files)
        private_hashes = set()
        private_sizes = set()
        for row in files:
            original = (task / row["private_path"]).resolve(strict=True)
            self.assertTrue(original.is_relative_to(provenance))
            private_hashes.add(row["sha256"])
            private_sizes.add(original.stat().st_size)
            self.assertEqual(hashlib.sha256(original.read_bytes()).hexdigest(), row["sha256"])

        with tempfile.TemporaryDirectory() as temporary:
            for level in ("issue", "solution"):
                with self.subTest(level=level):
                    unit = HarborTaskUnit(package, package.paths.evaluations[level], "test")
                    stage = HarborTaskMaterializer().materialize(
                        [unit], Path(temporary) / level, HarborEvaluationConfig(evaluation_level=level)
                    )
                    workspace = stage.task_dir(unit) / "environment"
                    for path in workspace.rglob("*"):
                        self.assertNotEqual(path.suffix, ".wandb", str(path))
                        if path.is_file() and path.stat().st_size in private_sizes:
                            self.assertNotIn(hashlib.sha256(path.read_bytes()).hexdigest(), private_hashes, str(path))
                    results = workspace / "results"
                    final = json.loads((results / "final_metrics.json").read_text())
                    last = json.loads((results / "metrics_rank0.jsonl").read_text().splitlines()[-1])
                    self.assertEqual(last, {"step": final["step"], **final["evaluation"]})

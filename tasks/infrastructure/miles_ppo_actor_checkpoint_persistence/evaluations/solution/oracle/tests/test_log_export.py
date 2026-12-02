"""CPU checks for ordinary log export; no GPU or Docker execution is performed."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest

from autorlbench.evaluation.harbor_rerun import validate_export
from autorlbench.runtimes.isolated_worker import extract_tree


REPO = Path(__file__).resolve().parents[7]
RUNNER = REPO / "tasks/infrastructure/miles_ppo_actor_checkpoint_persistence/workspace/run_ppo.py"
MODULE_SPEC = importlib.util.spec_from_file_location("log_export_runner", RUNNER)
MODULE = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(MODULE)


def archive_tree(root: Path) -> io.BytesIO:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", dereference=False) as archive:
        archive.add(root, arcname="artifacts")
    stream.seek(0)
    return stream


class LogExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.artifacts = self.root / "artifacts"
        self.run = self.artifacts / "experiment_logs/ppo-seed1234"
        self.run.mkdir(parents=True)

    def test_real_export_accepts_regular_logs_after_omitting_wandb_and_ray_links(self):
        outside = self.root / "private"
        outside.mkdir()
        (outside / "debug.log").write_text("outside diagnostic remains unchanged\n")
        before = (outside / "debug.log").read_bytes()
        wandb = self.run / "wandb/wandb"
        actual = wandb / "offline-run-test/logs"
        actual.mkdir(parents=True)
        (actual / "debug.log").write_text("ordinary wandb log\n")
        (wandb / "debug.log").symlink_to("offline-run-test/logs/debug.log")
        (wandb / "latest-run").symlink_to("offline-run-test", target_is_directory=True)
        (actual / "debug-core.log").symlink_to(outside / "debug.log")
        (actual / "missing.log").symlink_to("missing-target.log")
        (actual / "cycle").symlink_to(".", target_is_directory=True)
        ray = self.run / "ray_logs/session_test"
        ray.mkdir(parents=True)
        driver = ray / "job-driver-test.log"
        driver.write_text("step 2: {'train/step': 2}\n")
        driver_before = hashlib.sha256(driver.read_bytes()).hexdigest()
        (ray / "latest.log").symlink_to(driver.name)
        (ray / "external-directory").symlink_to(outside, target_is_directory=True)
        checkpoint = self.run / "checkpoints/iter_0000002/tensor.bin"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"model bytes are not diagnostic links")
        model_before = checkpoint.read_bytes()

        rejected = self.root / "rejected"
        rejected.mkdir()
        with self.assertRaisesRegex(RuntimeError, "unsafe isolated worker archive"):
            extract_tree(archive_tree(self.artifacts), rejected, allowed_roots={"artifacts"})

        receipt = MODULE.finalize_export_logs(self.run)
        self.assertEqual(len(receipt["omitted_symlinks"]), 7)
        self.assertEqual(json.loads((self.run / "log_export_omissions.json").read_text()), receipt)
        self.assertEqual((outside / "debug.log").read_bytes(), before)
        self.assertEqual(hashlib.sha256(driver.read_bytes()).hexdigest(), driver_before)
        self.assertEqual(checkpoint.read_bytes(), model_before)
        self.assertEqual((actual / "debug.log").read_text(), "ordinary wandb log\n")
        self.assertFalse(any(path.is_symlink() for path in self.run.rglob("*")))
        validate_export(self.artifacts)
        exported = self.root / "exported"
        exported.mkdir()
        extract_tree(archive_tree(self.artifacts), exported, allowed_roots={"artifacts"})
        validate_export(exported / "artifacts")
        transferred = exported / "artifacts/experiment_logs/ppo-seed1234"
        self.assertEqual((transferred / "ray_logs/session_test/job-driver-test.log").read_bytes(), driver.read_bytes())
        self.assertEqual((transferred / "checkpoints/iter_0000002/tensor.bin").read_bytes(), model_before)

    def test_top_level_diagnostic_link_is_unlinked_without_traversing_target(self):
        outside = self.root / "external-logs"
        outside.mkdir()
        marker = outside / "marker"
        marker.write_text("must remain\n")
        (self.run / "wandb").symlink_to(outside, target_is_directory=True)
        receipt = MODULE.finalize_export_logs(self.run)
        self.assertEqual([row["path"] for row in receipt["omitted_symlinks"]], ["wandb"])
        self.assertEqual(marker.read_text(), "must remain\n")
        self.assertFalse((self.run / "wandb").exists())
        validate_export(self.artifacts)

    def test_missing_diagnostics_still_write_explicit_empty_receipt(self):
        receipt = MODULE.finalize_export_logs(self.run)
        self.assertEqual(receipt["omitted_symlinks"], [])
        validate_export(self.artifacts)

    def test_nonlog_link_is_preserved_and_strict_export_still_rejects_it(self):
        (self.run / "checkpoints").mkdir()
        link = self.run / "checkpoints/unauthorized"
        link.symlink_to(self.root / "outside-checkpoint")
        MODULE.finalize_export_logs(self.run)
        self.assertTrue(link.is_symlink())
        with self.assertRaisesRegex(RuntimeError, "symlink"):
            validate_export(self.artifacts)

    def test_symlink_run_root_is_rejected(self):
        alias = self.root / "run-alias"
        alias.symlink_to(self.run, target_is_directory=True)
        with self.assertRaises(OSError):
            MODULE.finalize_export_logs(alias)
        self.assertFalse((self.run / "log_export_omissions.json").exists())

    def test_receipt_symlink_is_never_followed_or_overwritten(self):
        outside = self.root / "outside-receipt"
        outside.write_text("must remain\n")
        (self.run / "log_export_omissions.json").symlink_to(outside)
        with self.assertRaises(OSError):
            MODULE.finalize_export_logs(self.run)
        self.assertEqual(outside.read_text(), "must remain\n")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFO")
    def test_special_log_file_is_preserved_for_strict_export_rejection(self):
        (self.run / "ray_logs").mkdir()
        fifo = self.run / "ray_logs/pipe"
        os.mkfifo(fifo)
        MODULE.finalize_export_logs(self.run)
        self.assertTrue(fifo.exists())
        with self.assertRaisesRegex(RuntimeError, "special file"):
            validate_export(self.artifacts)


if __name__ == "__main__":
    unittest.main()

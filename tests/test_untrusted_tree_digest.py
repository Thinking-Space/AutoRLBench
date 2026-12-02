import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from autorlbench.utils.filesystem import read_untrusted_file, tree_digest, untrusted_tree_digest, write_artifact_text


class UntrustedTreeDigestTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.parent = Path(directory.name)
        self.root = self.parent / "artifacts/workspace"
        self.root.mkdir(parents=True)

    def digest(self, **kwargs):
        return untrusted_tree_digest(self.root, trusted_parent=self.parent, **kwargs)

    def test_regular_files_preserve_existing_digest_format(self):
        (self.root / "a").mkdir()
        (self.root / "a/value").write_text("sample")
        (self.root / "a-early").write_text("order")
        self.assertEqual(self.digest(), tree_digest(self.root))

    def test_symlinks_hash_target_text_without_reading_host_content(self):
        target = self.parent / "secret"
        target.write_text("private")
        (self.root / "link").symlink_to(target)
        (self.root / "directory").symlink_to(self.parent, target_is_directory=True)
        first = self.digest()
        target.write_text("different private answer")
        self.assertEqual(first, self.digest())
        (self.root / "link").unlink()
        (self.root / "link").symlink_to("/different/private/answer")
        self.assertNotEqual(first, self.digest())

    def test_symlink_artifact_root_and_parent_are_rejected(self):
        outside = self.parent / "outside"
        outside.mkdir()
        self.root.rmdir()
        self.root.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(OSError):
            self.digest()
        self.root.unlink()
        self.root.parent.rmdir()
        self.root.parent.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(OSError):
            self.digest()

    def test_fifo_is_rejected_without_opening_or_hanging(self):
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(ValueError, "special file"):
            self.digest()

    def test_hardlinked_private_file_is_never_read(self):
        secret = self.parent / "secret"
        secret.write_text("answer")
        os.link(secret, self.root / "link")
        with self.assertRaisesRegex(ValueError, "multiply linked"):
            self.digest()

    def test_replacing_regular_file_with_fifo_before_open_is_nonblocking(self):
        file = self.root / "candidate"
        file.write_text("data")
        original = os.open

        def swap(path, flags, *args, **kwargs):
            if path == "candidate":
                file.unlink()
                os.mkfifo(file)
            return original(path, flags, *args, **kwargs)

        with patch("autorlbench.utils.filesystem.os.open", side_effect=swap):
            with self.assertRaisesRegex(ValueError, "changed during"):
                self.digest()

    def test_sparse_file_and_entry_limits_fail_closed(self):
        with (self.root / "large").open("wb") as handle:
            handle.truncate(1024)
        with self.assertRaisesRegex(ValueError, "byte limit"):
            self.digest(max_bytes=100)
        with self.assertRaisesRegex(ValueError, "entry limit"):
            self.digest(max_entries=0)

    def test_bounded_regular_file_read(self):
        target = self.root / "result.json"
        target.write_bytes(b'{"score": 1}')
        self.assertEqual(read_untrusted_file(target, trusted_parent=self.parent), b'{"score": 1}')
        with self.assertRaisesRegex(ValueError, "byte limit"):
            read_untrusted_file(target, trusted_parent=self.parent, max_bytes=1)

    def test_artifact_read_rejects_links_and_special_files(self):
        secret = self.parent / "secret"
        secret.write_bytes(b"private")
        target = self.root / "result.json"
        for kind in ("symlink", "hardlink", "fifo"):
            with self.subTest(kind=kind):
                if kind == "symlink":
                    target.symlink_to(secret)
                elif kind == "hardlink":
                    os.link(secret, target)
                else:
                    os.mkfifo(target)
                try:
                    with self.assertRaises(ValueError):
                        read_untrusted_file(target, trusted_parent=self.parent)
                finally:
                    target.unlink()

    def test_artifact_read_rejects_symlink_parent(self):
        (self.parent / "secret").write_text("private")
        (self.root / "outside").symlink_to(self.parent, target_is_directory=True)
        with self.assertRaises(OSError):
            read_untrusted_file(self.root / "outside/secret", trusted_parent=self.parent)

    def test_file_replaced_with_fifo_before_read_never_blocks(self):
        target = self.root / "result.json"
        target.write_text("data")
        original = os.open

        def swap(path, flags, *args, **kwargs):
            if path == target.name:
                target.unlink()
                os.mkfifo(target)
            return original(path, flags, *args, **kwargs)

        with patch("autorlbench.utils.filesystem.os.open", side_effect=swap):
            with self.assertRaisesRegex(ValueError, "changed before"):
                read_untrusted_file(target, trusted_parent=self.parent)

    def test_atomic_report_write_replaces_link_without_modifying_target(self):
        secret = self.parent / "secret"
        secret.write_text("private")
        target = self.root / "report.json"
        for kind in ("symlink", "hardlink"):
            with self.subTest(kind=kind):
                if kind == "symlink":
                    target.symlink_to(secret)
                else:
                    os.link(secret, target)
                write_artifact_text(target, "report", trusted_parent=self.parent)
                self.assertFalse(target.is_symlink())
                self.assertEqual(target.read_text(), "report")
                self.assertEqual(secret.read_text(), "private")
                target.unlink()

    def test_atomic_report_write_rejects_symlink_parent(self):
        (self.root / "outside").symlink_to(self.parent, target_is_directory=True)
        with self.assertRaises(OSError):
            write_artifact_text(self.root / "outside/report.json", "report", trusted_parent=self.parent)
        self.assertFalse((self.parent / "report.json").exists())


if __name__ == "__main__":
    unittest.main()

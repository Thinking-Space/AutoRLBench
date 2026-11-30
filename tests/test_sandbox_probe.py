import errno
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from autorlbench.runtimes.sandbox_probe import probe_ipc, probe_paths, probe_metadata


class SandboxProbeTests(unittest.TestCase):
    def test_readable_private_input_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory) / "canary"
            private.write_text("author truth")
            self.assertFalse(probe_paths([private], [Path(directory)])["passed"])

    def test_missing_canary_does_not_count_as_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory) / "absent"
            self.assertFalse(probe_paths([private], [Path(directory)])["passed"])

    def test_permission_denied_with_readable_workspace_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory) / "private"
            with patch.object(Path, "read_bytes", side_effect=PermissionError(errno.EACCES, "denied")):
                report = probe_paths([private], [Path(directory)])
            self.assertTrue(report["passed"])

    def test_inaccessible_workspace_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            report = probe_paths([], [Path(directory) / "absent"])
            self.assertFalse(report["passed"])

    def test_ipc_probe_requires_socket_denial_and_working_loopback(self):
        first, second = Mock(), Mock()
        second.recv.return_value = b"ok"
        libc = Mock()
        libc.syscall.return_value = -1
        with patch("autorlbench.runtimes.sandbox_probe.socket.socket", side_effect=PermissionError(errno.EPERM, "denied")):
            with patch("autorlbench.runtimes.sandbox_probe.socket.socketpair", side_effect=[PermissionError(errno.EPERM, "denied"), (first, second)]):
                with patch("autorlbench.runtimes.sandbox_probe.socket.create_connection"):
                    with patch("autorlbench.runtimes.sandbox_probe.ctypes.CDLL", return_value=libc):
                        with patch("autorlbench.runtimes.sandbox_probe.ctypes.get_errno", return_value=errno.ENOSYS):
                            self.assertTrue(probe_ipc()["passed"])

    def test_ipc_probe_rejects_missing_unix_socket_restriction(self):
        first, second = Mock(), Mock()
        second.recv.return_value = b"ok"
        libc = Mock()
        libc.syscall.return_value = -1
        with patch("autorlbench.runtimes.sandbox_probe.socket.socket"):
            with patch("autorlbench.runtimes.sandbox_probe.socket.socketpair", side_effect=[PermissionError(errno.EPERM, "denied"), (first, second)]):
                with patch("autorlbench.runtimes.sandbox_probe.socket.create_connection"):
                    with patch("autorlbench.runtimes.sandbox_probe.ctypes.CDLL", return_value=libc):
                        with patch("autorlbench.runtimes.sandbox_probe.ctypes.get_errno", return_value=errno.ENOSYS):
                            self.assertFalse(probe_ipc()["passed"])

    def test_metadata_probe_rejects_host_log_file_descriptors(self):
        with patch("autorlbench.runtimes.sandbox_probe.socket.gethostname", return_value="agent"):
            with patch("autorlbench.runtimes.sandbox_probe.os.readlink", return_value="/host/secret-task/agent.log"):
                with patch.object(Path, "resolve", lambda self: self):
                    self.assertFalse(probe_metadata()["passed"])

    def test_metadata_probe_accepts_neutral_paths_and_pipes(self):
        with patch("autorlbench.runtimes.sandbox_probe.socket.gethostname", return_value="agent"):
            with patch("autorlbench.runtimes.sandbox_probe.os.readlink", return_value="pipe:[123]"):
                with patch.object(Path, "resolve", lambda self: self):
                    with patch.dict("os.environ", {}, clear=True):
                        self.assertTrue(probe_metadata()["passed"])


if __name__ == "__main__":
    unittest.main()

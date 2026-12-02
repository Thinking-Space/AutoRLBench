"""Adversarial checks for the verifier-only disposable worker boundary."""
import io
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import tarfile
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from autorlbench.runtimes import isolated_worker as client
from autorlbench.evaluation.container_io import export_container_tree
from autorlbench.evaluation.worker_broker import WorkerServer, check_container, collect_outputs, execute_worker, readable_public_inputs, validate_request, worker_argv


def request():
    return {"version": 1, "command": ["python3", "/workspace/main.py"],
            "targets": ["/workspace"], "env": {}, "cwd": "/workspace", "timeout": 10, "gpus": False}


class WorkerArchiveTests(unittest.TestCase):
    def test_safe_internal_symlink_is_flattened_and_external_links_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public = root / "public"; public.mkdir()
            (public / "data").write_text("public")
            (public / "link").symlink_to("data")
            blob = io.BytesIO()
            with tarfile.open(fileobj=blob, mode="w|") as archive:
                client.export_tree(archive, public, "0")
            blob.seek(0)
            output = root / "output"; output.mkdir()
            client.extract_tree(blob, output, allowed_roots={"0"})
            self.assertEqual((output / "0/link").read_text(), "public")
            self.assertFalse((output / "0/link").is_symlink())
            (root / "secret").write_text("oracle")
            (public / "escape").symlink_to(root / "secret")
            with tarfile.open(fileobj=io.BytesIO(), mode="w|") as archive:
                with self.assertRaisesRegex(RuntimeError, "escapes"):
                    client.export_tree(archive, public, "0")

    def test_tar_links_traversal_devices_duplicates_and_wrong_roots_fail(self):
        for name, kind in [("../secret", tarfile.REGTYPE), ("/private", tarfile.REGTYPE),
                           ("outputs/a", tarfile.SYMTYPE), ("outputs/a", tarfile.LNKTYPE),
                           ("outputs/a", tarfile.FIFOTYPE), ("private/a", tarfile.REGTYPE)]:
            with self.subTest(name=name, kind=kind), tempfile.TemporaryDirectory() as directory:
                blob = io.BytesIO()
                with tarfile.open(fileobj=blob, mode="w") as archive:
                    info = tarfile.TarInfo(name); info.type = kind; info.linkname = "/tests/oracle"
                    archive.addfile(info)
                blob.seek(0)
                with self.assertRaisesRegex(RuntimeError, "unsafe"):
                    client.extract_tree(blob, directory, allowed_roots={"outputs"})

    def test_output_destination_cannot_be_symlink_or_nonempty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root / "existing").write_text("keep")
            with self.assertRaisesRegex(RuntimeError, "fresh"):
                client.extract_tree(io.BytesIO(), root, allowed_roots={"outputs"})


class WorkerPolicyTests(unittest.TestCase):
    def test_untrusted_requests_cannot_select_host_paths_or_credentials(self):
        for update in [{"targets": ["/tests"]}, {"targets": ["/inputs/../tests"]},
                       {"targets": ["/workspace", "/workspace"]}, {"cwd": "/tests"},
                       {"env": {"OPENAI_API_KEY": "secret"}}, {"env": {"LD_PRELOAD": "x"}},
                       {"timeout": float("nan")}, {"timeout": 0}, {"command": "sh"}]:
            with self.subTest(update=update), self.assertRaises((ValueError, TypeError)):
                validate_request({**request(), **update})

    def test_worker_has_no_tests_socket_or_upstream_environment(self):
        argv = worker_argv({"image": "fixture", "gpus": 1}, request(), "worker", Path("/neutral/input"), Path("/neutral/output"))
        for option in ["--network=none", "--ipc=private", "--cap-drop=ALL", "--cgroupns=private", "--init", "--no-healthcheck"]:
            self.assertIn(option, argv)
        binds = [argv[i + 1] for i, item in enumerate(argv) if item == "--mount"]
        self.assertEqual(len(binds), 1)
        self.assertTrue(binds[0].endswith("target=/workspace,readonly"))
        self.assertFalse(any("target=/outputs" in bind for bind in binds))
        self.assertIn("mkdir -p /workspace /outputs", argv[-1])
        self.assertFalse(any("/tests" in bind or "sock" in bind for bind in binds))
        self.assertNotIn("OPENAI_API_KEY", " ".join(argv))
        self.assertIn("force_frameworks=FRAMEWORKS", argv[-1])
        self.assertNotIn("/outputs/home", argv[-1])

    def test_image_environment_is_erased_before_init_and_runtime_keeps_gpu_libraries(self):
        argv = worker_argv({"image": "sha256:" + "a" * 64, "gpus": 0}, request(), "worker",
                           Path("/input"), Path("/output"), image_env={
                               "TASK_SECRET": "", "LD_LIBRARY_PATH": "/usr/local/cuda/lib64"})
        image_index = argv.index("sha256:" + "a" * 64)
        self.assertIn("TASK_SECRET=", argv[:image_index])
        self.assertIn("LD_LIBRARY_PATH=/usr/local/cuda/lib64", argv[:image_index])
        self.assertIn("LD_LIBRARY_PATH=/usr/local/cuda/lib64", argv[-1])
        self.assertNotIn("TASK_SECRET", argv[-1])

    def test_worker_rejects_unexpected_mounts_before_start_and_confirms_cleanup(self):
        for bad_mount in (False, True):
            with self.subTest(bad_mount=bad_mount), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); inputs = root / "inputs"; inputs.mkdir()
                output = root / "outputs"; output.mkdir()
                calls = []
                record = {"Mounts": [
                    {"Type": "bind", "Source": str(inputs / "0"), "Destination": "/workspace", "RW": False}],
                    "HostConfig": {"NetworkMode": "none", "IpcMode": "private", "CgroupnsMode": "private",
                                   "CapDrop": ["ALL"], "SecurityOpt": ["no-new-privileges:true"]},
                    "State": {"Status": "exited", "Running": False, "Paused": False, "Restarting": False, "ExitCode": 7}}
                if bad_mount:
                    record["Mounts"].append({"Type": "volume", "Destination": "/tests"})
                def docker(argv, **kwargs):
                    calls.append(argv)
                    return subprocess.CompletedProcess(argv, 0, json.dumps([record]), "")
                process = Mock(); process.poll.return_value = 0
                with patch("autorlbench.evaluation.worker_broker.image_environment", return_value=("sha256:" + "a" * 64, {"SECRET": ""})), \
                     patch("autorlbench.evaluation.worker_broker.subprocess.run", side_effect=docker), \
                     patch("autorlbench.evaluation.worker_broker.subprocess.Popen", return_value=process) as start, \
                     patch("autorlbench.evaluation.worker_broker.collect_outputs") as collect:
                    if bad_mount:
                        with self.assertRaisesRegex(RuntimeError, "unexpected mounts"):
                            execute_worker({"image": "fixture"}, request(), inputs, output, cancelled=threading.Event())
                        start.assert_not_called()
                        collect.assert_not_called()
                    else:
                        result = execute_worker({"image": "fixture"}, request(), inputs, output, cancelled=threading.Event())
                        self.assertEqual(result["returncode"], 7)
                        start.assert_called_once()
                        collect.assert_called_once()
                self.assertEqual(calls[-1][1:3], ["rm", "--force"])

    def test_extra_image_volume_and_shared_namespace_are_rejected(self):
        record = {"Mounts": [{"Type": "bind", "Source": "/public", "Destination": "/workspace", "RW": False}],
                  "HostConfig": {"NetworkMode": "none", "IpcMode": "private", "CgroupnsMode": "private",
                                 "CapDrop": ["ALL"], "SecurityOpt": ["no-new-privileges:true"]}}
        expected = {"/workspace": ("/public", False)}
        check_container(record, expected)
        record["HostConfig"]["PidMode"] = "host"
        with self.assertRaisesRegex(RuntimeError, "isolation"):
            check_container(record, expected)
        record["HostConfig"].pop("PidMode")
        record["Mounts"].append({"Type": "volume", "Destination": "/tests"})
        with self.assertRaisesRegex(RuntimeError, "mounts"):
            check_container(record, expected)

    def test_cancellation_interrupts_incomplete_request_and_joins_handlers(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            server = WorkerServer(Path(directory), {"image": "fixture", "gpus": 0})
            thread = threading.Thread(target=server.serve_forever); thread.start()
            connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                connection.connect(str(Path(directory) / "control.sock"))
                connection.sendall(b'{"version":')
                deadline = time.monotonic() + 2
                while not server.connections and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(server.connections)
                server.cancel()
                server.shutdown()
                stopped = threading.Event()
                closer = threading.Thread(target=lambda: (server.server_close(), stopped.set()))
                closer.start()
                self.assertTrue(stopped.wait(2), "incomplete upload blocked worker shutdown")
                closer.join(2)
            finally:
                connection.close()
                server.shutdown(); server.server_close(); thread.join()

    def test_protocol_transfers_public_inputs_and_only_stopped_outputs(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            root = Path(directory)
            service = root / "service"; service.mkdir()
            public = root / "public"; public.mkdir()
            (public / "main.py").write_text("print('candidate')")
            secret = root / "private-oracle"; secret.write_text("answer")
            observed = []
            def worker(control, config, inputs, output, *, cancelled):
                observed.append(sorted(path.name for path in inputs.iterdir()))
                self.assertEqual((inputs / "0/main.py").read_text(), "print('candidate')")
                self.assertFalse((inputs / "private-oracle").exists())
                (output / "raw.json").write_text('[1,2,3]')
                return {"status": "ok", "returncode": 7, "stdout": "candidate", "stderr": ""}
            server = WorkerServer(service, {"image": "fixture", "gpus": 0})
            thread = threading.Thread(target=server.serve_forever); thread.start()
            try:
                with patch.object(client, "SOCKET", str(service / "control.sock")), \
                     patch("autorlbench.evaluation.worker_broker.execute_worker", side_effect=worker):
                    result = client.run_worker(["python3", "/workspace/main.py"], inputs={str(public): "/workspace"},
                                               output_dir=root / "result", timeout=10)
                self.assertEqual(result.returncode, 7)
                self.assertEqual((root / "result/raw.json").read_text(), '[1,2,3]')
                self.assertEqual(observed, [["0"]])
            finally:
                server.shutdown(); server.server_close(); thread.join()


class WorkerUserCompatibilityTests(unittest.TestCase):
    @staticmethod
    def archive(entries):
        blob = io.BytesIO()
        with tarfile.open(fileobj=blob, mode="w") as archive:
            directory = tarfile.TarInfo("outputs")
            directory.type = tarfile.DIRTYPE
            directory.mode = 0
            directory.uid = directory.gid = 0
            archive.addfile(directory)
            for name, kind, data in entries:
                info = tarfile.TarInfo(name)
                info.type, info.mode, info.uid, info.gid = kind, 0, 0, 0
                if kind == tarfile.REGTYPE:
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
                else:
                    info.linkname = "/tests/oracle"
                    archive.addfile(info)
        blob.seek(0)
        return blob

    def test_public_permissions_work_without_container_dac_capabilities(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            public = inputs / "0"
            public.mkdir(parents=True)
            nested = public / "nested"
            nested.mkdir(mode=0o700)
            regular, executable = nested / "data", nested / "python"
            regular.write_text("public input"); regular.chmod(0o600)
            executable.write_text("public executable"); executable.chmod(0o700)
            readable_public_inputs(inputs)
            self.assertEqual(stat.S_IMODE(root.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(inputs.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(public.stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE(nested.stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE(regular.stat().st_mode), 0o644)
            self.assertEqual(stat.S_IMODE(executable.stat().st_mode), 0o755)

    def test_public_permission_rewrite_never_follows_oracle_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            secret = root / "secret"; secret.write_text("oracle"); secret.chmod(0o600)
            inputs = root / "inputs"; inputs.mkdir()
            (inputs / "0").symlink_to(secret)
            with self.assertRaisesRegex(RuntimeError, "symlink"):
                readable_public_inputs(inputs)
            self.assertEqual(stat.S_IMODE(secret.stat().st_mode), 0o600)

    def test_daemon_stream_copies_root_mode_zero_outputs_to_client_owned_files(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            process = Mock()
            process.stdout = self.archive([("outputs/raw.json", tarfile.REGTYPE, b'{"value":1}')])
            process.returncode = process.poll.return_value = 0
            with patch("autorlbench.evaluation.worker_broker.subprocess.Popen", return_value=process) as copy:
                collect_outputs("stopped", output, cancelled=threading.Event())
            self.assertEqual(copy.call_args.args[0], ["docker", "cp", "stopped:/outputs", "-"])
            self.assertIs(copy.call_args.kwargs["stdout"], subprocess.PIPE)
            self.assertEqual((output / "raw.json").read_text(), '{"value":1}')
            self.assertEqual((output / "raw.json").stat().st_uid, os.getuid())
            self.assertEqual((output / "raw.json").stat().st_nlink, 1)
            self.assertFalse((output / "outputs").exists())

    def test_daemon_archive_rejects_links_devices_and_private_path_traversal(self):
        for name, kind in [("outputs/link", tarfile.SYMTYPE), ("outputs/link", tarfile.LNKTYPE),
                           ("outputs/fifo", tarfile.FIFOTYPE), ("outputs/../../oracle", tarfile.REGTYPE),
                           ("private/answer", tarfile.REGTYPE)]:
            with self.subTest(name=name, kind=kind), tempfile.TemporaryDirectory() as directory:
                process = Mock()
                process.stdout = self.archive([(name, kind, b"answer")])
                process.returncode = process.poll.return_value = 0
                with patch("autorlbench.evaluation.worker_broker.subprocess.Popen", return_value=process):
                    with self.assertRaisesRegex(RuntimeError, "unsafe"):
                        collect_outputs("stopped", Path(directory), cancelled=threading.Event())
                process.wait.assert_called()

    def test_cancelled_copy_kills_client_process_and_closes_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            cancelled = threading.Event(); cancelled.set()
            process = Mock(); process.poll.return_value = None
            process.stdout = io.BytesIO()
            with patch("autorlbench.evaluation.worker_broker.subprocess.Popen", return_value=process):
                with self.assertRaisesRegex(RuntimeError, "cancelled"):
                    collect_outputs("stopped", Path(directory), cancelled=cancelled)
            process.kill.assert_called_once()
            process.wait.assert_called_once()
            self.assertTrue(process.stdout.closed)

    def test_shared_export_uses_source_basename_and_requires_successful_copy(self):
        for code in (0, 1):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as directory:
                blob = io.BytesIO()
                with tarfile.open(fileobj=blob, mode="w") as archive:
                    info = tarfile.TarInfo("artifacts"); info.type = tarfile.DIRTYPE
                    archive.addfile(info)
                blob.seek(0)
                process = Mock(); process.stdout = blob
                process.returncode = process.poll.return_value = code
                with patch("autorlbench.evaluation.container_io.subprocess.Popen", return_value=process) as cp:
                    if code:
                        with self.assertRaisesRegex(RuntimeError, "cannot collect"):
                            export_container_tree("stopped", "/logs/artifacts", Path(directory))
                    else:
                        self.assertEqual(export_container_tree("stopped", "/logs/artifacts", Path(directory)),
                                         Path(directory) / "artifacts")
                self.assertEqual(cp.call_args.args[0], ["docker", "cp", "stopped:/logs/artifacts", "-"])

    def test_output_copy_error_still_removes_the_container(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); inputs = root / "inputs"; inputs.mkdir()
            (inputs / "0").mkdir()
            output = root / "outputs"; output.mkdir()
            record = {"Mounts": [{"Type": "bind", "Source": str(inputs / "0"),
                                  "Destination": "/workspace", "RW": False}],
                      "HostConfig": {"NetworkMode": "none", "IpcMode": "private", "CgroupnsMode": "private",
                                     "CapDrop": ["ALL"], "SecurityOpt": ["no-new-privileges:true"]},
                      "State": {"Status": "exited", "Running": False, "Paused": False,
                                "Restarting": False, "ExitCode": 0}}
            calls = []
            def docker(argv, **kwargs):
                calls.append(argv[1])
                return subprocess.CompletedProcess(argv, 0, json.dumps([record]), "")
            process = Mock(); process.poll.return_value = 0
            with patch("autorlbench.evaluation.worker_broker.image_environment", return_value=("sha256:" + "a" * 64, {})), \
                 patch("autorlbench.evaluation.worker_broker.subprocess.run", side_effect=docker), \
                 patch("autorlbench.evaluation.worker_broker.subprocess.Popen", return_value=process), \
                 patch("autorlbench.evaluation.worker_broker.collect_outputs", side_effect=RuntimeError("unsafe tar")):
                with self.assertRaisesRegex(RuntimeError, "unsafe tar"):
                    execute_worker({"image": "fixture"}, request(), inputs, output, cancelled=threading.Event())
            self.assertEqual(calls[-1], "rm")

    def test_outputs_are_collected_after_shutdown_and_before_container_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); inputs = root / "inputs"; inputs.mkdir()
            (inputs / "0").mkdir()
            output = root / "outputs"; output.mkdir()
            record = {"Mounts": [{"Type": "bind", "Source": str(inputs / "0"),
                                  "Destination": "/workspace", "RW": False}],
                      "HostConfig": {"NetworkMode": "none", "IpcMode": "private", "CgroupnsMode": "private",
                                     "CapDrop": ["ALL"], "SecurityOpt": ["no-new-privileges:true"]},
                      "State": {"Status": "exited", "Running": False, "Paused": False,
                                "Restarting": False, "ExitCode": 0}}
            calls = []
            def docker(argv, **kwargs):
                calls.append(argv[1])
                return subprocess.CompletedProcess(argv, 0, json.dumps([record]), "")
            def collect(*args, **kwargs):
                self.assertEqual(calls[-1], "inspect")
                calls.append("collect")
            process = Mock(); process.poll.return_value = 0
            with patch("autorlbench.evaluation.worker_broker.image_environment", return_value=("sha256:" + "a" * 64, {})), \
                 patch("autorlbench.evaluation.worker_broker.subprocess.run", side_effect=docker), \
                 patch("autorlbench.evaluation.worker_broker.subprocess.Popen", return_value=process), \
                 patch("autorlbench.evaluation.worker_broker.collect_outputs", side_effect=collect):
                execute_worker({"image": "fixture"}, request(), inputs, output, cancelled=threading.Event())
            self.assertEqual(calls[-3:], ["inspect", "collect", "rm"])


if __name__ == "__main__":
    unittest.main()

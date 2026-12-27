from pathlib import Path
from contextlib import ExitStack
import array
import ctypes
import errno
import os
import socket
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, call, patch

from autorlbench.runtimes import agent_namespace as namespace
from autorlbench.runtimes.agent_namespace import agent_environment, enter_mounts, main, run_sandbox, stage_cli_views, validate_runtime_links


MODULE = "autorlbench.runtimes.agent_namespace."


class AgentNamespaceTests(unittest.TestCase):
    def setUp(self):
        identity = patch(MODULE + "mount_namespace_identity", return_value="mnt:[parent]")
        identity.start()
        self.addCleanup(identity.stop)
        network = patch(MODULE + "network_namespace_identity", return_value="net:[parent]")
        network.start()
        self.addCleanup(network.stop)

    def test_namespace_creation_failure_does_not_launch_agent(self):
        arguments = ["--workspace", "/workspace", "--prepared", "/autorlbench/prepared",
                     "--scratch", "/private/scratch", "--probe-dir", "/private/run",
                     "--", "/private/llrun", "--", "agent"]
        relay = Mock()
        channel = Mock()
        channel.fileno.return_value = 123
        stop = Mock()
        relay.start_broker.return_value = (channel, stop)
        with patch("autorlbench.runtimes.agent_namespace.load_relay_module", return_value=relay), patch.dict("os.environ", {"MODEL": "test-model"}):
            with patch("autorlbench.runtimes.agent_namespace.subprocess.call", return_value=1) as run:
                self.assertEqual(main(arguments), 1)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0][0], "unshare")
        self.assertNotIn("--mount-proc", run.call_args.args[0])
        self.assertNotIn("--user", run.call_args.args[0])
        self.assertIn("--pid", run.call_args.args[0])
        self.assertIn("--kill-child", run.call_args.args[0])
        launch = run.call_args.args[0]
        self.assertEqual(launch[launch.index("--propagation") + 1], "unchanged")
        self.assertEqual(launch[launch.index("--parent-mount-ns") + 1], "mnt:[parent]")
        self.assertEqual(launch[launch.index("--parent-net-ns") + 1], "net:[parent]")
        self.assertNotIn("--net", run.call_args.args[0])
        self.assertIn("--ipc", run.call_args.args[0])
        self.assertIn("--uts", run.call_args.args[0])
        self.assertEqual(run.call_args.kwargs["pass_fds"], (123,))
        stop.assert_called_once()

    def test_child_requires_private_channel_before_mounting(self):
        arguments = ["--child", "--workspace", "/workspace", "--prepared", "/prepared",
                     "--scratch", "/private/scratch", "--probe-dir", "/private/run",
                     "--", "llrun", "--", "agent"]
        with patch("autorlbench.runtimes.agent_namespace.load_relay_module", return_value=Mock()):
            with patch("autorlbench.runtimes.agent_namespace.enter_mounts") as mounts:
                with self.assertRaisesRegex(RuntimeError, "private model relay"):
                    main(arguments)
        mounts.assert_not_called()

    def test_broker_destination_is_removed_from_child_environment(self):
        relay = Mock()
        channel = Mock()
        channel.fileno.return_value = 123
        relay.start_broker.return_value = (channel, Mock())
        arguments = ["--workspace", "/workspace", "--prepared", "/prepared",
                     "--scratch", "/scratch", "--probe-dir", "/run-dir", "--", "llrun", "--", "agent"]
        with patch.dict("os.environ", {"AUTORLBENCH_BROKER_OPENAI_URL": "https://model.example/v1", "MODEL": "test-model"}):
            with patch("autorlbench.runtimes.agent_namespace.load_relay_module", return_value=relay):
                with patch("autorlbench.runtimes.agent_namespace.subprocess.call", return_value=0):
                    self.assertEqual(main(arguments), 0)
            import os
            self.assertNotIn("AUTORLBENCH_BROKER_OPENAI_URL", os.environ)
        relay.start_broker.assert_called_once_with({"openai": "https://model.example/v1"}, models={"openai": {"test-model"}})

    def test_mount_failure_is_fatal(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            with patch(MODULE + "load_isolation_module", return_value=Mock()):
                with patch(MODULE + "new_filesystem", side_effect=OSError(errno.EACCES, "mount denied")):
                    with patch(MODULE + "bind") as bind, patch.object(os, "chroot", create=True) as chroot:
                        with self.assertRaises(OSError):
                            enter_mounts(root / "workspace", root / "prepared", root / "scratch",
                                         root=root / "namespace", logs=root / "logs", launcher=root / "llrun")
            bind.assert_not_called()
            chroot.assert_not_called()

    def test_parent_namespace_is_never_modified(self):
        with patch(MODULE + "os.getpid", return_value=1):
            with patch(MODULE + "mount_attributes") as attributes:
                with self.assertRaisesRegex(RuntimeError, "private mount and PID"):
                    namespace.make_mounts_private("mnt:[parent]")
        attributes.assert_not_called()

    def test_mount_namespace_without_pid_namespace_is_rejected(self):
        with patch(MODULE + "os.getpid", return_value=123):
            with patch(MODULE + "mount_attributes") as attributes:
                with self.assertRaisesRegex(RuntimeError, "private mount and PID"):
                    namespace.make_mounts_private("mnt:[different]")
        attributes.assert_not_called()

    def test_private_propagation_failure_prevents_staging_and_mounting(self):
        arguments = ["--child", "--relay-fd", "123", "--parent-mount-ns", "mnt:[parent]",
                     "--parent-net-ns", "net:[parent]",
                     "--workspace", "/workspace", "--prepared", "/prepared",
                     "--scratch", "/private/scratch", "--probe-dir", "/private/run",
                     "--logs", "/logs", "--launcher", "/llrun", "--cli", "codex",
                     "--", "llrun", "--", "agent"]
        with ExitStack() as stack:
            stack.enter_context(patch(MODULE + "load_relay_module", return_value=Mock()))
            stack.enter_context(patch(MODULE + "mount_namespace_identity", return_value="mnt:[child]"))
            stack.enter_context(patch(MODULE + "os.getpid", return_value=1))
            stack.enter_context(patch(MODULE + "mount_attributes", side_effect=OSError(errno.EPERM, "denied")))
            staging = stack.enter_context(patch(MODULE + "stage_cli_views"))
            mounts = stack.enter_context(patch(MODULE + "enter_mounts"))
            agent = stack.enter_context(patch(MODULE + "run_sandbox"))
            with self.assertRaises(OSError):
                main(arguments)
        staging.assert_not_called()
        mounts.assert_not_called()
        agent.assert_not_called()

    def test_private_propagation_is_verified_after_syscall(self):
        for propagation in ("shared:17", "master:17"):
            with self.subTest(propagation=propagation), ExitStack() as stack:
                stack.enter_context(patch(MODULE + "os.getpid", return_value=1))
                attributes = stack.enter_context(patch(MODULE + "mount_attributes"))
                stack.enter_context(patch.object(Path, "read_text", return_value=
                    f"1 0 0:1 / / rw {propagation} - tmpfs tmpfs rw\n"))
                with self.assertRaisesRegex(RuntimeError, "propagation is not private"):
                    namespace.make_mounts_private("mnt:[different]")
                attributes.assert_called_once_with("/", recursive=True, private=True)

    def test_network_helper_maps_ids_and_opens_the_new_namespace(self):
        with ExitStack() as stack:
            stack.enter_context(patch(MODULE + "network_namespace_identity", return_value="net:[child]"))
            libc = stack.enter_context(patch(MODULE + "ctypes.CDLL"))
            libc.return_value.unshare.return_value = 0
            writes = stack.enter_context(patch.object(Path, "write_text", autospec=True))
            stack.enter_context(patch(MODULE + "os.geteuid", return_value=0))
            loopback = stack.enter_context(patch(MODULE + "enable_loopback"))
            open_fd = stack.enter_context(patch(MODULE + "os.open", return_value=41))
            self.assertEqual(namespace._open_network_namespace("net:[parent]"), 41)
        libc.return_value.unshare.assert_called_once_with(0x10000000 | 0x40000000)
        self.assertEqual(writes.call_args_list, [
            call(Path("/proc/self/setgroups"), "deny\n"),
            call(Path("/proc/self/uid_map"), "0 0 1\n"),
            call(Path("/proc/self/gid_map"), "0 0 1\n"),
        ])
        loopback.assert_called_once_with()
        open_fd.assert_called_once_with("/proc/self/ns/net", os.O_RDONLY)

    def test_parent_receives_and_joins_the_helpers_namespace(self):
        with tempfile.TemporaryFile() as handle, ExitStack() as stack:
            parent, helper = socket.socketpair()
            stack.enter_context(parent)
            stack.enter_context(helper)
            helper.sendmsg([b"N"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [handle.fileno()]))])
            stack.enter_context(patch(MODULE + "sys.platform", "linux"))
            stack.enter_context(patch(MODULE + "socket.socketpair", return_value=(parent, helper)))
            stack.enter_context(patch(MODULE + "os.fork", return_value=17))
            wait = stack.enter_context(patch(MODULE + "os.waitpid", return_value=(17, 0)))
            netfd = namespace.precreate_network_namespace("net:[parent]")
            stack.callback(os.close, netfd)
            wait.assert_called_once_with(17, 0)
            self.assertTrue(os.path.samestat(os.fstat(netfd), os.fstat(handle.fileno())))
            libc = stack.enter_context(patch(MODULE + "ctypes.CDLL"))
            libc.return_value.setns.return_value = 0
            namespace.join_network_namespace(netfd)
            libc.return_value.setns.assert_called_once_with(netfd, 0)

    def test_readonly_clone_preserves_inherited_flags_and_restricts_descendants(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            calls = []

            def syscall(number, *arguments):
                if number == 442:
                    attr = ctypes.cast(arguments[3], ctypes.POINTER(namespace.MountAttr)).contents
                    calls.append((number, arguments[0].value, arguments[1].value,
                                  arguments[2].value, attr.attr_set, attr.attr_clr, attr.propagation))
                else:
                    calls.append((number,))
                return 51 if number == 428 else 0

            with patch(MODULE + "mount_syscall", side_effect=syscall):
                with patch(MODULE + "os.close") as close:
                    namespace.bind(source, root / "target")
            self.assertEqual(calls, [(428,), (442, 51, b"", 0x8000 | 0x1000, 3, 0, 1 << 18), (429,)])
            close.assert_called_once_with(51)

    def test_failed_clone_restriction_never_attaches_and_closes_fd(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            source = root / "source"
            source.write_text("public runtime")
            (root / "target").touch()
            with ExitStack() as stack:
                stack.enter_context(patch(MODULE + "mount_syscall", return_value=51))
                stack.enter_context(patch(MODULE + "mount_attributes", side_effect=OSError(errno.EPERM, "denied")))
                attach = stack.enter_context(patch(MODULE + "attach_mount"))
                close = stack.enter_context(patch(MODULE + "os.close"))
                with self.assertRaises(OSError):
                    namespace.bind(source, root / "target")
            attach.assert_not_called()
            close.assert_called_once_with(51)

    def test_new_filesystem_closes_context_and_mount_on_attach_failure(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with ExitStack() as stack:
                stack.enter_context(patch(MODULE + "mount_syscall", side_effect=[50, 0, 51]))
                stack.enter_context(patch(MODULE + "attach_mount", side_effect=OSError(errno.EACCES, "denied")))
                close = stack.enter_context(patch(MODULE + "os.close"))
                with self.assertRaises(OSError):
                    namespace.new_filesystem("proc", Path(directory) / "proc")
            self.assertEqual(close.call_args_list, [call(51), call(50)])

    def test_new_filesystem_closes_context_when_fsmount_fails(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with ExitStack() as stack:
                stack.enter_context(patch(MODULE + "mount_syscall", side_effect=[50, 0, OSError(errno.EPERM, "masked proc")]))
                attach = stack.enter_context(patch(MODULE + "attach_mount"))
                close = stack.enter_context(patch(MODULE + "os.close"))
                with self.assertRaises(OSError):
                    namespace.new_filesystem("proc", Path(directory) / "proc")
            attach.assert_not_called()
            close.assert_called_once_with(50)

    def test_mount_target_symlink_does_not_change_host_file(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            source = root / "public"
            source.write_text("public")
            host_file = root / "host-private"
            host_file.write_text("host content")
            target = root / "target"
            target.symlink_to(host_file)
            with patch(MODULE + "mount_syscall") as mount:
                with self.assertRaisesRegex(RuntimeError, "symlink"):
                    namespace.bind(source, target)
            mount.assert_not_called()
            self.assertEqual(host_file.read_text(), "host content")
            self.assertEqual(target.readlink(), host_file)

    def test_private_symlink_mask_rebuilds_view_without_modifying_source(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            source = root / "source"
            target = root / "view"
            (source / "bin").mkdir(parents=True)
            private = source / "bin/secret"
            private.symlink_to("/host/secret-task/cli")
            (source / "bin/public").write_text("public runtime")
            (source / "bin/safe-link").symlink_to("public")

            def mount_tmpfs(filesystem, destination, **kwargs):
                self.assertEqual(filesystem, "tmpfs")
                self.assertTrue(target in destination.parents)
                destination.mkdir(parents=True)

            with ExitStack() as stack:
                stack.enter_context(patch(MODULE + "new_filesystem", side_effect=mount_tmpfs))
                bind = stack.enter_context(patch(MODULE + "bind"))
                attributes = stack.enter_context(patch(MODULE + "mount_attributes"))
                namespace.mask_runtime_paths(source, target, [private])
            self.assertFalse((target / "bin/secret").exists())
            self.assertFalse((target / "bin/secret").is_symlink())
            self.assertEqual((target / "bin/safe-link").readlink(), Path("public"))
            self.assertEqual(private.readlink(), Path("/host/secret-task/cli"))
            self.assertEqual((source / "bin/public").read_text(), "public runtime")
            bind.assert_called_once_with(source / "bin/public", target / "bin/public")
            attributes.assert_called_once_with(target / "bin", readonly=True)

    def test_probe_failure_prevents_agent_start(self):
        with tempfile.TemporaryDirectory() as directory:
            run_root = Path(directory)
            for name in ("sandbox_probe.py", "network_probe.py"):
                (run_root / name).write_text("raise SystemExit(1)")
            with patch("autorlbench.runtimes.agent_namespace.subprocess.run",
                       return_value=subprocess.CompletedProcess([], 1)):
                with patch("autorlbench.runtimes.agent_namespace.pipe_call") as agent:
                    code = run_sandbox(["llrun", "--rw", "/workspace", "--", "agent"], run_root)
            self.assertEqual(code, 96)
            agent.assert_not_called()

    def test_both_probes_share_agent_allowlist(self):
        with tempfile.TemporaryDirectory() as directory:
            run_root = Path(directory)
            for name in ("sandbox_probe.py", "network_probe.py"):
                (run_root / name).write_text("raise SystemExit(0)")
            command = ["llrun", "--rw", "/workspace", "--ro", "/prepared", "--", "agent"]
            with patch("autorlbench.runtimes.agent_namespace.subprocess.run",
                       return_value=subprocess.CompletedProcess([], 0)) as probe:
                with patch("autorlbench.runtimes.agent_namespace.pipe_call", return_value=0) as agent:
                    self.assertEqual(run_sandbox(command, run_root), 0)
            self.assertEqual(probe.call_count, 2)
            for call in probe.call_args_list:
                self.assertEqual(call.args[0][:-3], command[:-1])
                self.assertEqual(call.args[0][-3:], ["python3", "-I", "-"])
            agent.assert_called_once_with(command, env=None)

    def test_operator_paths_do_not_cross_environment_boundary(self):
        env = agent_environment({"PATH": "/user/task-root/bin", "TASK_ID": "secret-bug",
                                 "REMOTE_CACHE_ROOT": "/cache/secret-bug", "CLI_CODEX_DIR": "/secret-bug/cli",
                                 "HOME": "/user/secret-bug", "MODEL": "model"}, ["cli", "node"])
        self.assertFalse(any("secret-bug" in value for value in env.values()))
        self.assertEqual(env["AUTORLBENCH_TASK_ID"], "task")
        self.assertEqual(env["HOME"], "/tmp/home")
        self.assertIn("/agent-tools/cli", env["PATH"])

    def test_cli_copy_rewrites_wrapper_and_absolute_link(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "task-name" / "cli"
            source.mkdir(parents=True)
            (source / "wrapper").write_text(f"#!/bin/sh\nexec {source}/actual\n")
            (source / "link").symlink_to(source / "actual")
            views = stage_cli_views({"cli": source}, root / "views")
            self.assertNotIn("task-name", (views["cli"] / "wrapper").read_text())
            self.assertEqual(str((views["cli"] / "link").readlink()), "/agent-tools/cli/actual")
            self.assertIn("task-name", (source / "wrapper").read_text())

    def test_cli_copy_rejects_link_to_shared_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "cli"
            source.mkdir()
            (source / "escape").symlink_to("../../oracle")
            with self.assertRaisesRegex(RuntimeError, "escapes"):
                stage_cli_views({"cli": source}, root / "views")

    def test_nested_cli_entrypoints_use_staged_tools(self):
        layouts = {
            "codex": "node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl/bin/codex",
            "qwen": "node_modules/@qwen-code/qwen-code/cli-entry.js",
            "dsh": "node_modules/.bin/dsh",
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            roots = {name: root / "trial" / name for name in ("entry", "cli", "node")}
            for directory in roots.values():
                directory.mkdir(parents=True)
            node = roots["node"] / "bin/node"
            node.parent.mkdir()
            node.touch(mode=0o755)
            for cli, relative in layouts.items():
                target = roots["cli"] / relative
                target.parent.mkdir(parents=True)
                target.touch(mode=0o755)
                runner = f"{node} " if cli == "qwen" else ""
                entry = roots["entry"] / cli
                entry.write_text(f'#!/bin/sh\nexec {runner}{target} "$@"\n')
                entry.chmod(0o755)

            views = stage_cli_views(roots, root / "staged")
            for cli, relative in layouts.items():
                with self.subTest(cli=cli):
                    runner = "/agent-tools/node/bin/node " if cli == "qwen" else ""
                    entry = views["entry"] / cli
                    self.assertEqual(entry.read_text(), f'#!/bin/sh\nexec {runner}/agent-tools/cli/{relative} "$@"\n')
                    self.assertTrue(os.access(entry, os.X_OK))
                    self.assertTrue(os.access(views["cli"] / relative, os.X_OK))

    def test_cli_preflight_failure_blocks_agent(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_root = Path(temporary)
            for name in ("sandbox_probe.py", "network_probe.py"):
                (run_root / name).write_text("pass")
            results = [subprocess.CompletedProcess([], code, stdout="") for code in (0, 0, 1)]
            with patch("autorlbench.runtimes.agent_namespace.subprocess.run", side_effect=results):
                with patch("autorlbench.runtimes.agent_namespace.pipe_call") as agent:
                    self.assertEqual(run_sandbox(["llrun", "--", "agent"], run_root, cli="codex"), 96)
            agent.assert_not_called()

    def test_system_wrapper_must_not_reveal_host_run_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            wrapper = root / "tool"
            wrapper.write_text("#!/bin/sh\nexec /host/secret-task/cli \"$@\"\n")
            wrapper.chmod(0o755)
            with self.assertRaisesRegex(RuntimeError, "private host path"):
                validate_runtime_links(root, [Path("/host/secret-task")])

    def test_system_link_cannot_reveal_shared_host_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "tool").symlink_to("/user/secret-task/cli")
            with self.assertRaisesRegex(RuntimeError, "private host path"):
                validate_runtime_links(root, [])

    def test_relative_system_link_cannot_reveal_shared_host_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "tool").symlink_to(os.path.relpath("/user/secret-task/cli", root))
            with self.assertRaisesRegex(RuntimeError, "private host path"):
                validate_runtime_links(root, [])


if __name__ == "__main__":
    unittest.main()

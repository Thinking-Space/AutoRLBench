"""Run an external agent in private Linux mount, PID, IPC and network namespaces.

This standalone launcher changes mounts only in its own namespace. Shared
platform files are never deleted. Missing namespace or mount support is fatal.
Landlock remains the file allowlist inside this boundary.
"""
from __future__ import annotations

import argparse
import array
import ctypes
import errno
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import socket
import struct
import fcntl
import shutil
import threading
import platform

# Agent-visible paths are independent of every operator, task and cache name.
SYSTEM_TREES = ("/usr", "/opt/venv", "/opt/conda", "/opt/nvidia", "/opt/cuda", "/lib", "/lib64", "/bin", "/sbin")
ETC_INPUTS = ("ld.so.cache", "ld.so.conf", "ld.so.conf.d", "ssl", "pki", "ca-certificates",
              "nsswitch.conf", "localtime", "timezone", "alternatives", "OpenCL", "vulkan")
ENV_KEYS = frozenset({
    "LANG", "LC_ALL", "TERM", "COLORTERM", "TZ", "MODEL", "EFFORT", "INSTR",
    "OPENAI_API_KEY", "OPENAI_MODEL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL", "XAI_API_KEY",
    "OPENROUTER_API_KEY", "GROK_MODEL", "GROK_SESSION_ID", "CODEX_HOME", "DSH_HOME",
    # MiniMax Code CLI data root (sessions/config live under $MINIMAX_DATA_DIR).
    "MINIMAX_DATA_DIR",
    "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "IS_SANDBOX",
    "FORCE_AUTO_BACKGROUND_TASKS", "ENABLE_BACKGROUND_TASKS", "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "LD_LIBRARY_PATH",
    # Thinking-budget override for gateway model aliases whose upstream rejects
    # thinking budgets (claude-code sends one at effort=max); run_trial only
    # forwards it when explicitly set, so every other config is unaffected.
    "MAX_THINKING_TOKENS",
    # antigravity-cli (agy) drives its model traffic through the fixed inference
    # broker as an enterprise model gateway (OpenAI wire protocol or Gemini
    # genai wire protocol on the loopback relay). The URL and key cross the
    # namespace boundary exactly like the other
    # CLI credentials; the tier vars pin auxiliary background tasks to the
    # operator-selected model so the broker's model gate never rejects them.
    "AGY_LLM_GATEWAY_URL", "AGY_LLM_GATEWAY_API_KEY", "AGY_LLM_GATEWAY_MODELS",
    "AGY_LLM_GATEWAY_EXTRA_MODELS", "AGY_LLM_GATEWAY_WIRE_PROTOCOL",
    "AGY_LLM_GATEWAY_TIER_FLASH", "AGY_LLM_GATEWAY_TIER_FLASH_LITE",
    "AGY_LLM_GATEWAY_TIER_PRO", "GEMINI_CLI_TRUST_WORKSPACE",
})


def load_isolation_module():
    spec = importlib.util.spec_from_file_location("agent_image_isolation", Path(__file__).with_name("agent_isolation.py"))
    if spec is None or spec.loader is None:
        raise RuntimeError("image isolation module missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MountAttr(ctypes.Structure):
    _fields_ = [("attr_set", ctypes.c_uint64), ("attr_clr", ctypes.c_uint64),
                ("propagation", ctypes.c_uint64), ("userns_fd", ctypes.c_uint64)]


def mount_syscall(number: int, *arguments) -> int:
    """Use the Linux mount API without util-linux's implicit remounts.

    Container AppArmor profiles can reject legacy mount(2), including the
    propagation operations performed by unshare --mount-proc. Never fall back
    to running an agent without its mount, PID or network boundary.
    """
    if sys.platform != "linux" or platform.machine() not in ("x86_64", "aarch64"):
        raise RuntimeError("agent namespaces require Linux x86_64 or aarch64")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(ctypes.c_long(number), *arguments)
    if result == -1:
        raise OSError(ctypes.get_errno(), f"mount API syscall {number}")
    return result


def mount_attributes(path: Path | str, *, fd: int = -100, readonly: bool = False,
                     recursive: bool = False, private: bool = False) -> None:
    attributes = MountAttr((1 | 2) if readonly else 0, 0, (1 << 18) if private else 0, 0)
    flags = (0x8000 if recursive else 0) | (0x1000 if str(path) == "" else 0)
    mount_syscall(442, ctypes.c_int(fd), ctypes.c_char_p(os.fsencode(path)), ctypes.c_uint(flags),
                  ctypes.byref(attributes), ctypes.c_size_t(ctypes.sizeof(attributes)))


def mount_namespace_identity() -> str:
    return os.readlink("/proc/self/ns/mnt")


def network_namespace_identity() -> str:
    return os.readlink("/proc/self/ns/net")


def precreate_network_namespace(parent_namespace: str) -> int:
    """Create the user/net namespace pair through a forked helper.

    The devspace grants CAP_SYS_ADMIN but not CAP_NET_ADMIN in its initial
    namespace, so loopback can only be raised inside a nested user namespace.
    Neither in-process ordering around the chroot works: create_user_ns()
    rejects chrooted callers, and chroot(2) performed after entering the
    nested user namespace fails its initial-namespace capability check. The
    helper therefore runs before the chroot, maps uid/gid 0, brings loopback
    up under the nested CAP_NET_ADMIN, and passes the network namespace fd
    back through SCM_RIGHTS; the namespace survives for as long as the
    returned fd is held. The caller joins it after the chroot via
    join_network_namespace().
    """
    if sys.platform != "linux" or network_namespace_identity() != parent_namespace:
        raise RuntimeError("unexpected parent network namespace")
    ours, theirs = socket.socketpair()
    pid = os.fork()
    if pid == 0:
        status = 1
        try:
            ours.close()
            libc = ctypes.CDLL(None, use_errno=True)
            libc.unshare.argtypes = [ctypes.c_int]
            libc.unshare.restype = ctypes.c_int
            if libc.unshare(0x10000000 | 0x40000000):  # CLONE_NEWUSER | CLONE_NEWNET
                raise OSError(ctypes.get_errno(), "cannot create user/network namespace")
            # Map exactly the outer uid/gid to root in the new user namespace.
            # The kernel requires setgroups to be disabled before accepting
            # gid_map on runtimes that expose the control file.
            try:
                Path("/proc/self/setgroups").write_text("deny\n")
            except OSError as error:
                if error.errno not in (errno.ENOENT, errno.EPERM):
                    raise
            Path("/proc/self/uid_map").write_text("0 0 1\n")
            try:
                Path("/proc/self/gid_map").write_text("0 0 1\n")
            except OSError as error:
                if error.errno not in (errno.EPERM, errno.EINVAL):
                    raise
            if os.geteuid() != 0:
                raise RuntimeError("nested user namespace did not map root")
            if network_namespace_identity() == parent_namespace:
                raise RuntimeError("network namespace creation was ineffective")
            enable_loopback()
            held = os.open("/proc/self/ns/net", os.O_RDONLY)
            theirs.sendmsg([b"N"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [held]))])
            os.close(held)
            status = 0
        except BaseException:
            pass
        finally:
            try:
                theirs.close()
            except OSError:
                pass
            os._exit(status)
    theirs.close()
    try:
        data, ancdata, _, _ = ours.recvmsg(1, socket.CMSG_SPACE(4))
    finally:
        ours.close()
    netfd = None
    for level, kind, control in ancdata:
        if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
            fds = array.array("i")
            fds.frombytes(control[:4 * (len(control) // 4)])
            netfd = fds[0]
    _, status = os.waitpid(pid, 0)
    if netfd is None or data != b"N" or not os.WIFEXITED(status) or os.WEXITSTATUS(status):
        if netfd is not None:
            os.close(netfd)
        raise RuntimeError("network namespace helper failed")
    return netfd


def join_network_namespace(netfd: int) -> None:
    """Attach the pre-created network namespace after the chroot.

    setns(2) has no chroot restriction, and this process's initial-namespace
    capabilities are an ancestor of the helper's user namespace, which owns
    the network namespace -- the join is permitted exactly there, after the
    mount phase had to run with initial-namespace capabilities. Loopback is
    already up inside the namespace.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    libc.setns.argtypes = [ctypes.c_int, ctypes.c_int]
    libc.setns.restype = ctypes.c_int
    if libc.setns(netfd, 0):
        raise OSError(ctypes.get_errno(), "cannot join network namespace")


def make_mounts_private(parent_namespace: str) -> None:
    # --propagation unchanged only defers this operation until after unshare.
    # Refuse to touch mounts if the child did not actually get its own namespace.
    if os.getpid() != 1 or mount_namespace_identity() == parent_namespace:
        raise RuntimeError("private mount and PID namespaces were not created")
    mount_attributes("/", recursive=True, private=True)
    for row in Path("/proc/self/mountinfo").read_text().splitlines():
        fields = row.split()
        if any(value.startswith(("shared:", "master:")) for value in fields[6:fields.index("-")]):
            raise RuntimeError("mount propagation is not private")


def attach_mount(fd: int, target: Path) -> None:
    mount_syscall(429, ctypes.c_int(fd), ctypes.c_char_p(b""), ctypes.c_int(-100),
                  ctypes.c_char_p(os.fsencode(target)), ctypes.c_uint(4))


def ensure_mount_target(target: Path) -> None:
    """Reject symlinked mount targets and ancestors before any kernel call."""
    if target.is_symlink():
        raise RuntimeError("mount target must not be a symlink")
    current = target.parent
    while True:
        if current.is_symlink():
            raise RuntimeError("mount target ancestor must not be a symlink")
        if current == current.parent:
            break
        current = current.parent


def new_filesystem(filesystem: str, target: Path, *, options: dict | None = None,
                   attributes: int = 2 | 4) -> None:
    """Attach a new filesystem; proc is created in the child's PID namespace."""
    ensure_mount_target(target)
    target.mkdir(parents=True, exist_ok=True)
    context = mount_syscall(430, ctypes.c_char_p(filesystem.encode()), ctypes.c_uint(1))
    try:
        for key, value in (options or {}).items():
            mount_syscall(431, ctypes.c_int(context), ctypes.c_uint(0 if value is None else 1),
                          ctypes.c_char_p(key.encode()), ctypes.c_char_p(None if value is None else str(value).encode()),
                          ctypes.c_int(0))
        mount_syscall(431, ctypes.c_int(context), ctypes.c_uint(6),
                      ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_int(0))
        mounted = mount_syscall(432, ctypes.c_int(context), ctypes.c_uint(1), ctypes.c_uint(attributes))
        try:
            attach_mount(mounted, target)
        finally:
            os.close(mounted)
    finally:
        os.close(context)


def bind(source: Path, target: Path, *, readonly: bool = True) -> None:
    source = source.resolve(strict=True)
    ensure_mount_target(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        if source.is_dir():
            target.mkdir()
        else:
            target.touch()
    # Recursion preserves locked container submounts. Attribute changes add
    # restrictions without clearing inherited nodev/noexec/readonly flags.
    mounted = mount_syscall(428, ctypes.c_int(-100), ctypes.c_char_p(os.fsencode(source)),
                            ctypes.c_uint(1 | os.O_CLOEXEC | 0x8000))
    try:
        mount_attributes("", fd=mounted, readonly=readonly, recursive=True, private=True)
        attach_mount(mounted, target)
    finally:
        os.close(mounted)


def agent_environment(environ: dict[str, str], cli_names: list[str]) -> dict[str, str]:
    """Construct agent environment; operator paths never cross the boundary."""
    result = {key: value for key, value in environ.items() if key in ENV_KEYS}
    for key in ("LD_LIBRARY_PATH",):
        if key in result:
            entries = result[key].split(":")
            if any(not value.startswith(("/usr/", "/opt/", "/lib/", "/lib64/"))
                   or ".." in Path(value).parts for value in entries):
                raise RuntimeError("nonportable library path in agent environment")
    for key in ("CODEX_HOME", "DSH_HOME", "CLAUDE_CONFIG_DIR"):
        if key in result and not result[key].startswith(("/tmp/", "/logs/agent/")):
            raise RuntimeError("nonneutral CLI home")
    result.update({
        "PATH": ":".join([*("/agent-tools/" + name for name in cli_names),
                          *("/agent-tools/" + name + "/bin" for name in cli_names),
                          "/opt/venv/bin", "/usr/local/cuda/bin", "/usr/local/bin", "/usr/bin", "/bin"]),
        # A temporary path can still carry the task/cache name.  CLI homes are
        # staged separately below, so keep the process HOME completely fixed.
        "HOME": "/tmp/home",
        "USER": "agent", "LOGNAME": "agent", "PWD": "/workspace", "TMPDIR": "/tmp",
        "AUTORLBENCH_STAGE": "agent", "AUTORLBENCH_TASK_ID": "task",
        "AUTORLBENCH_EVALUATION_LEVEL": environ.get("AUTORLBENCH_EVALUATION_LEVEL", "issue"),
        "AUTORLBENCH_WORKSPACE": "/workspace", "AUTORLBENCH_RESULTS": "/logs/artifacts",
        "AUTORLBENCH_TASK_ROOT": "/autorlbench", "AUTORLBENCH_VISIBLE_TASK": "/autorlbench",
        "AUTORLBENCH_PREPARED": "/autorlbench/prepared", "AUTORLBENCH_MODELS": "/autorlbench/models",
        "AUTORLBENCH_DATASETS": "/autorlbench/datasets", "AUTORLBENCH_ENVIRONMENT": "",
        "BASH_ENV": "/autorlbench/prepared/autorlbench-activate.sh", "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "WANDB_MODE": "offline", "WANDB_SILENT": "true", "WANDB_API_KEY": "autorlbench-offline",
        "ANTHROPIC_BASE_URL": "http://127.0.0.1:18080/anthropic",
        "OPENAI_BASE_URL": "http://127.0.0.1:18080/openai", "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost",
    })
    return result


def private_runtime_links(root: Path, forbidden: list[Path]) -> list[Path]:
    """Find system wrappers/links that must not cross the neutral root."""
    prefixes = tuple(str(path) for path in forbidden)
    private = []
    safe = ("/usr/", "/opt/venv/", "/opt/conda/", "/opt/nvidia/", "/opt/cuda/", "/lib/", "/lib64/",
            "/bin/", "/sbin/", "/etc/", "/dev/", "/proc/", "/sys/", "/var/")
    def fail(error: OSError) -> None:
        raise RuntimeError(f"cannot inspect runtime path {root}") from error
    # ETC inputs include regular files (e.g. /etc/ld.so.cache): os.walk on a
    # non-directory reports NotADirectoryError through onerror, so a single
    # file is inspected as itself instead of being walked.
    if root.is_dir():
        walker = os.walk(root, followlinks=False, onerror=fail)
    else:
        walker = [(str(root.parent), [], [root.name])] if root.exists() else []
    for current, dirs, files in walker:
        for name in dirs + files:
            path = Path(current) / name
            if path.is_symlink():
                value = os.readlink(path)
                # Relative links are just as visible through readlink(), and
                # may encode an operator/task directory without using an
                # absolute prefix (e.g. ../../user/task-name/bin/tool).
                destination = os.path.normpath(os.path.join(str(path.parent), value))
                if (any(prefix in value or prefix in destination for prefix in prefixes)
                        or not destination.startswith(safe)):
                    private.append(path)
            elif path.is_file() and os.access(path, os.X_OK) and path.stat().st_size <= 1024 * 1024:
                with path.open("rb") as stream:
                    data = stream.read()
                if data.startswith(b"#!") and any(prefix.encode() in data for prefix in (*prefixes, "/user/", "/root/", "/home/")):
                    private.append(path)
    return private


def validate_runtime_links(root: Path, forbidden: list[Path]) -> None:
    if private_runtime_links(root, forbidden):
        raise RuntimeError("system wrapper or symlink reveals a private host path")


def mask_runtime_paths(source: Path, target: Path, paths: list[Path]) -> None:
    """Hide private image files without mutating shared runtime installations.

    A mount on a symlink would follow its target. Instead reconstruct that
    symlink's parent in a new tmpfs, preserving other entries as read-only
    mounts or their original links. No source directory is written to.
    """
    selected = [path for path in paths if path == source or source in path.parents]
    parents = sorted({path.parent for path in selected if path.is_symlink()}, key=lambda path: len(path.parts))
    replaced = []
    for parent in parents:
        if any(path == parent or path in parent.parents for path in selected if not path.is_symlink()):
            continue
        destination = target / parent.relative_to(source)
        new_filesystem("tmpfs", destination, options={"mode": "755"})
        for entry in parent.iterdir():
            if entry in selected:
                continue
            child = destination / entry.name
            if entry.is_symlink():
                child.symlink_to(os.readlink(entry))
            else:
                bind(entry, child)
        mount_attributes(destination, readonly=True)
        replaced.append(parent)
    masked = []
    for path in sorted(selected, key=lambda item: len(item.parts)):
        if path.is_symlink() or path.parent in replaced:
            continue
        if any(parent == path or parent in path.parents for parent in masked):
            continue
        destination = target / path.relative_to(source)
        if path.is_dir():
            new_filesystem("tmpfs", destination, options={"mode": "000"}, attributes=1 | 2 | 4 | 8)
        else:
            bind(Path("/dev/null"), destination)
        masked.append(path)


def stage_cli_views(cli_roots: dict[str, Path], destination: Path) -> dict[str, Path]:
    """Copy CLI tools, replacing host prefixes in wrappers and absolute links."""
    destination.mkdir(parents=True, exist_ok=False)
    replacements = {str(source): "/agent-tools/" + name for name, source in cli_roots.items()}
    # npm metadata often records the installation parent, without the CLI leaf.
    for source in cli_roots.values():
        for parent in source.parents:
            if len(parent.parts) > 2:
                replacements.setdefault(str(parent), "/agent-tools")
    replacements = dict(sorted(replacements.items(), key=lambda item: -len(item[0])))
    views = {}
    for name, source in cli_roots.items():
        target = destination / name
        shutil.copytree(source, target, symlinks=True)
        views[name] = target
        for current, dirs, files in os.walk(target, followlinks=False):
            for filename in dirs + files:
                path = Path(current) / filename
                if path.is_symlink():
                    value = os.readlink(path)
                    for old, new in replacements.items():
                        if value == old or value.startswith(old + "/"):
                            value = new + value[len(old):]
                            break
                    if value.startswith("/") and not value.startswith(("/agent-tools/", "/usr/", "/opt/", "/bin/", "/lib/", "/lib64/")):
                        raise RuntimeError("CLI link escapes its neutral installation")
                    if not value.startswith("/"):
                        normalized = os.path.normpath(str(path.parent.relative_to(destination) / value))
                        if normalized == ".." or normalized.startswith("../"):
                            raise RuntimeError("CLI relative link escapes its installation")
                    path.unlink()
                    path.symlink_to(value)
                elif path.is_file() and path.stat().st_size <= 8 * 1024 * 1024:
                    data = path.read_bytes()
                    if b"\x00" in data:
                        if any(prefix.encode() in data for prefix in replacements):
                            raise RuntimeError("CLI binary contains private installation paths")
                        continue
                    for old, new in replacements.items():
                        data = data.replace(old.encode(), new.encode())
                    path.write_bytes(data)
    return views


def enter_mounts(workspace: Path, prepared: Path, scratch: Path, *, root: Path | None = None,
                 logs: Path | None = None, launcher: Path | None = None,
                 cli_roots: dict[str, Path] | None = None, private_host_paths: tuple[Path, ...] = ()) -> None:
    """Create a neutral filesystem; host ancestor names are not even symlinks."""
    if root is None or logs is None or launcher is None:
        raise RuntimeError("neutral root, logs and launcher are required")
    cli_roots = cli_roots or {}
    isolation = load_isolation_module()
    isolation.verify_prepared_inputs(workspace, prepared)
    private = []
    forbidden = [root.parent, workspace, prepared, logs, scratch, *private_host_paths]
    for name in SYSTEM_TREES:
        source = Path(name).resolve()
        if any(source == path or source in path.parents for path in forbidden):
            raise RuntimeError("trial storage must be outside exposed system runtime trees")
    root.mkdir(parents=True, exist_ok=False)
    new_filesystem("tmpfs", root, options={"mode": "755"})
    bindings = []
    for name in SYSTEM_TREES:
        source = Path(name)
        if source.exists():
            source = source.resolve()
            private.extend(private_runtime_links(source, forbidden))
            private.extend(isolation.image_private_paths(source, workspace, prepared,
                excluded_paths=(root.parent, workspace, prepared, logs, scratch)))
            bindings.append((source, root / name.lstrip("/")))
    bindings += [(workspace, root / "workspace"), (prepared, root / "autorlbench/prepared"),
                 (logs / "agent", root / "logs/agent"), (logs / "artifacts", root / "logs/artifacts"),
                 (scratch, root / "tmp"), (launcher, root / "autorlbench/runner")]
    for name, source in cli_roots.items():
        if not name.isalnum():
            raise ValueError("CLI mount names must be alphanumeric")
        if not source.is_dir():
            raise RuntimeError("required CLI installation missing")
        private.extend(isolation.image_private_paths(source, workspace, prepared))
        bindings.append((source, root / "agent-tools" / name))
    for source, target in bindings:
        bind(source, target, readonly=target not in (root / "workspace", root / "logs/agent", root / "logs/artifacts", root / "tmp"))
    private = sorted(set(private), key=lambda path: (len(path.parts), str(path)))
    for source, target in bindings:
        mask_runtime_paths(source, target, private)
    etc = root / "etc"
    etc.mkdir()
    for name in ETC_INPUTS:
        source = Path("/etc") / name
        if source.exists():
            validate_runtime_links(source, forbidden)
            bind(source, etc / name)
    (etc / "passwd").write_text("root:x:0:0:agent:/tmp/home:/bin/bash\n")
    (etc / "group").write_text("root:x:0:\n")
    (etc / "hosts").write_text("127.0.0.1 localhost\n::1 localhost\n")
    (etc / "resolv.conf").write_text("")
    (etc / "hostname").write_text("agent\n")
    image_path = Path("/etc/autorlbench-image-path")
    if image_path.exists():
        isolation.validate_image_path(image_path)
        entries = image_path.read_text().strip().split(":")
        if any(not item.startswith(("/usr/", "/opt/", "/bin", "/sbin")) for item in entries):
            raise RuntimeError("image PATH points outside the neutral runtime")
        (etc / "autorlbench-image-path").write_text(":".join(entries) + "\n")
    # Never clone inherited /proc: it still exposes the parent's PID view even
    # after unshare --pid. Create proc for this namespace, then verify its view.
    new_filesystem("proc", root / "proc", attributes=2 | 4 | 8)
    if os.readlink(root / "proc/self") != str(os.getpid()):
        raise RuntimeError("proc does not belong to the private PID namespace")
    for name in ("devices", "bus/pci", "class", "module"):
        source = Path("/sys") / name
        if source.exists():
            bind(source, root / "sys" / name)
    # Do not expose /dev/tty from the supervising session. Interactive tools
    # can allocate terminals through the private devpts instance below.
    for name in ("null", "zero", "full", "random", "urandom", "dri", "infiniband", "kfd"):
        source = Path("/dev") / name
        if source.exists():
            bind(source, root / "dev" / name, readonly=False)
    for source in Path("/dev").glob("nvidia*"):
        bind(source, root / "dev" / source.name, readonly=False)
    for name in ("run", "var/tmp", "dev/shm", "dev/pts", "autorlbench/models", "autorlbench/datasets", "tmp/home"):
        (root / name).mkdir(parents=True, exist_ok=True)
    new_filesystem("devpts", root / "dev/pts",
                   options={"newinstance": None, "ptmxmode": "0666", "mode": "0620"}, attributes=2 | 8)
    (root / "dev/ptmx").symlink_to("pts/ptmx")
    for name, destination in (("fd", "/proc/self/fd"), ("stdin", "/proc/self/fd/0"),
                              ("stdout", "/proc/self/fd/1"), ("stderr", "/proc/self/fd/2")):
        (root / "dev" / name).symlink_to(destination)
    for name in ("tests", "solution", "autorlbench/environment", "private-cache/runtime-assets", "logs/verifier"):
        directory = root / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / ".autorlbench-isolation-canary").write_text("private-boundary-check\n")
    os.chroot(root)
    os.chdir("/workspace")


def pipe_call(command: list[str], *, env: dict[str, str] | None = None) -> int:
    """Use pipes so /proc/self/fd cannot disclose host log/instruction paths."""
    child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    def forward(source, destination, close=False):
        try:
            while True:
                data = source.read1(65536) if hasattr(source, "read1") else source.read(65536)
                if not data:
                    break
                destination.write(data)
                destination.flush()
        except (BrokenPipeError, OSError):
            pass
        finally:
            if close:
                destination.close()
    threading.Thread(target=forward, args=(sys.stdin.buffer, child.stdin, True), daemon=True).start()
    outputs = [threading.Thread(target=forward, args=(source, destination), daemon=True)
               for source, destination in ((child.stdout, sys.stdout.buffer), (child.stderr, sys.stderr.buffer))]
    for thread in outputs:
        thread.start()
    result = child.wait()
    for thread in outputs:
        thread.join()
    return result


def run_sandbox(command: list[str], probe_dir: Path, *, env=None, probes=None, cli=None) -> int:
    if "--" not in command:
        raise ValueError("expected llrun arguments followed by -- and the agent command")
    sandbox = command[:command.index("--") + 1]
    opened = probes is None
    if probes is None:
        probes = [(name, (probe_dir / name).read_text(), (probe_dir / report).open("w"))
                  for name, report in (("sandbox_probe.py", "filesystem-isolation.json"),
                                       ("network_probe.py", "network-isolation.json"))]
    try:
        for name, source, output in probes:
            result = subprocess.run([*sandbox, "python3", "-I", "-"], input=source,
                                    text=True, capture_output=True, env=env, timeout=120)
            output.write(result.stdout or "")
            output.flush()
            if result.returncode:
                print(f"agent namespace: {name} failed; refusing agent startup", file=sys.stderr)
                if result.stderr:
                    print(result.stderr[-8192:], file=sys.stderr)
                return 96
        if cli:
            # Check runtime compatibility in the exact boundary before a score
            # can be produced. Torch is optional; installed Torch must import.
            checks = [[*sandbox, cli, "--version"], [*sandbox, "python3", "-I", "-c",
                "import importlib.util; s=importlib.util.find_spec('torch'); "
                "exec('import torch; print(torch.cuda.device_count())') if s else None"]]
            for check in checks:
                result = subprocess.run(check, stdin=subprocess.DEVNULL, capture_output=True, env=env, timeout=120)
                if result.returncode:
                    print("agent namespace: CLI/GPU compatibility preflight failed", file=sys.stderr)
                    if result.stderr:
                        print(result.stderr[-8192:].decode(errors="replace"), file=sys.stderr)
                    return 96
        return pipe_call(command, env=env)
    finally:
        if opened:
            for _, _, output in probes:
                output.close()


def drop_capabilities() -> None:
    """Prevent an agent from undoing mounts or entering a host namespace."""
    libc = ctypes.CDLL(None, use_errno=True)
    for capability in range(64):
        if libc.prctl(24, capability, 0, 0, 0):  # PR_CAPBSET_DROP
            if ctypes.get_errno() == errno.EINVAL:
                break
            raise OSError(ctypes.get_errno(), "cannot drop capability bounding set")

    class Header(ctypes.Structure):
        _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]

    class Data(ctypes.Structure):
        _fields_ = [("effective", ctypes.c_uint32), ("permitted", ctypes.c_uint32), ("inheritable", ctypes.c_uint32)]

    header = Header(0x20080522, 0)
    data = (Data * 2)()
    if libc.capset(ctypes.byref(header), ctypes.byref(data)):
        raise OSError(ctypes.get_errno(), "cannot clear capabilities")
    # The supervisor must not expose descriptors or environment through ptrace.
    for option, value in ((4, 0), (38, 1)):  # PR_SET_DUMPABLE, PR_SET_NO_NEW_PRIVS
        if libc.prctl(option, value, 0, 0, 0):
            raise OSError(ctypes.get_errno(), "cannot lock down agent supervisor")
    status = Path("/proc/self/status").read_text()
    for line in status.splitlines():
        if line.startswith(("CapEff:", "CapPrm:", "CapBnd:", "CapAmb:")) and int(line.split()[1], 16):
            raise RuntimeError("agent namespace retained capabilities")


def enable_loopback() -> None:
    """Bring up only lo in the fresh network namespace, without an ip binary."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as control:
        request = struct.pack("16sH14s", b"lo", 0, b"")
        current = fcntl.ioctl(control.fileno(), 0x8913, request)  # SIOCGIFFLAGS
        flags = struct.unpack("16sH14s", current)[1] | 1  # IFF_UP
        fcntl.ioctl(control.fileno(), 0x8914, struct.pack("16sH14s", b"lo", flags, b""))


def load_relay_module():
    relay_spec = importlib.util.spec_from_file_location("autorlbench_api_relay", Path(__file__).with_name("api_relay.py"))
    if relay_spec is None or relay_spec.loader is None:
        raise RuntimeError("API relay module missing")
    relay_module = importlib.util.module_from_spec(relay_spec)
    relay_spec.loader.exec_module(relay_module)
    return relay_module


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--relay-fd", type=int)
    parser.add_argument("--parent-mount-ns")
    parser.add_argument("--parent-net-ns")
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--launcher", type=Path)
    parser.add_argument("--cli-root", action="append", default=[])
    parser.add_argument("--cli", choices=("claude", "codex", "qwen", "dsh", "grok", "agy", "mcode"))
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("agent command required")
    for name, value in (("workspace", args.workspace), ("prepared", args.prepared),
                        ("scratch", args.scratch), ("probe directory", args.probe_dir)):
        resolved = value.resolve()
        if any(resolved == Path(base) or Path(base) in resolved.parents
               for base in ("/tmp", "/var/tmp", "/run", "/dev/shm")):
            raise ValueError(f"{name} must be outside host temporary directories")
    relay_module = load_relay_module()
    if not args.child:
        # PID namespace hides the host driver, its credentials, preparation
        # processes and their open descriptors from /proc. Kill orphan children
        # when the namespace exits, including timeout paths.
        endpoints = {
            key: os.environ.pop(f"AUTORLBENCH_BROKER_{key.upper()}_URL", "")
            for key in ("anthropic", "openai", "google")
        }
        selected = {value for key in ("MODEL", "OPENAI_MODEL", "GROK_MODEL", "ANTHROPIC_MODEL")
                    if (value := os.environ.get(key))}
        if not selected:
            raise RuntimeError("model selection required for inference broker")
        selected |= {value.split("/", 1)[1] for value in selected if "/" in value}
        control, stop_broker = relay_module.start_broker(
            {key: value for key, value in endpoints.items() if value},
            models={key: selected for key, value in endpoints.items() if value})
        try:
            return subprocess.call([
                # Do not ask util-linux to remount inherited / or /proc. The
                # child makes its own mounts private with mount_setattr before
                # attaching anything. Retain the original user namespace:
                # locked container proc masks prevent mounting fresh proc in
                # a nested unprivileged user namespace on Linux 5.15.
                "unshare", "--mount", "--propagation", "unchanged", "--ipc", "--uts", "--pid", "--fork", "--kill-child",
                sys.executable, "-I", str(Path(__file__).resolve()), "--child",
                "--parent-mount-ns", mount_namespace_identity(),
                "--parent-net-ns", network_namespace_identity(),
                "--relay-fd", str(control.fileno()), *(argv if argv is not None else sys.argv[1:]),
            ], pass_fds=(control.fileno(),))
        finally:
            control.close()
            stop_broker()
    if args.relay_fd is None:
        raise RuntimeError("agent namespace requires a private model relay channel")
    if args.logs is None or args.launcher is None or args.cli is None:
        raise RuntimeError("neutral runtime bindings and CLI preflight are required")
    if not args.parent_mount_ns or not args.parent_net_ns:
        raise RuntimeError("parent mount and network namespace identities are required")
    make_mounts_private(args.parent_mount_ns)
    cli_roots = {}
    for item in args.cli_root:
        name, separator, source = item.partition("=")
        if not separator or name in cli_roots:
            raise ValueError("invalid CLI root mapping")
        cli_roots[name] = Path(source).resolve(strict=True)
    environment = agent_environment(dict(os.environ), list(cli_roots))
    private_host_paths = tuple(cli_roots.values()) + tuple(
        Path(value).resolve() for key in ("REMOTE_CACHE_ROOT", "CACHE_ROOT", "REMOTE_USER_ROOT")
        if (value := os.environ.get(key)))
    cli_roots = stage_cli_views(cli_roots, args.probe_dir.resolve() / ".cli-runtime")
    probes = [(name, (args.probe_dir / name).read_text(), (args.probe_dir / report).open("w"))
              for name, report in (("sandbox_probe.py", "filesystem-isolation.json"),
                                   ("network_probe.py", "network-isolation.json"))]
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.sethostname(b"agent", 5):
        raise OSError(ctypes.get_errno(), "cannot isolate hostname")
    # The user/net namespace pair must be created while this process is still
    # un-chrooted: create_user_ns() rejects chrooted callers, and chroot(2)
    # after entering the nested user namespace would fail its initial-
    # namespace capability check. A forked helper pre-creates the netns with
    # loopback up; this process joins it right after the chroot.
    netfd = precreate_network_namespace(args.parent_net_ns)
    enter_mounts(args.workspace.resolve(), args.prepared.resolve(), args.scratch.resolve(),
                 root=args.probe_dir.resolve() / ".namespace-root", logs=args.logs.resolve(),
                 launcher=args.launcher.resolve(), cli_roots=cli_roots, private_host_paths=private_host_paths)
    # Mounts and fresh proc were created while retaining the container's
    # initial user namespace; the chroot above kept this process's initial-
    # namespace capabilities, which setns(2) accepts for a network namespace
    # owned by the helper's descendant user namespace.
    join_network_namespace(netfd)
    os.close(netfd)
    drop_capabilities()
    relay_server = relay_module.start_relay(args.relay_fd, port=18080)
    try:
        return run_sandbox(command, args.probe_dir, env=environment, probes=probes, cli=args.cli)
    finally:
        for _, _, output in probes:
            output.close()
        relay_server.shutdown()
        relay_server.server_close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
        print(f"agent namespace: isolation unavailable: {error}", file=sys.stderr)
        raise SystemExit(96)

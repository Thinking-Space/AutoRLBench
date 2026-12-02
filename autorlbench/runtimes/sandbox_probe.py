"""Check private filesystem boundaries from the final agent sandbox.

The launcher places a canary at each denied location before this standalone
stdlib probe runs. Missing files count as failures: cleanup is not isolation.
"""
from __future__ import annotations

import errno
import ctypes
import json
import os
from pathlib import Path
import socket


def probe_paths(denied: list[Path], readable: list[Path]) -> dict:
    checks = []
    for path in denied:
        try:
            path.read_bytes()
        except OSError as exc:
            passed = exc.errno in (errno.EACCES, errno.EPERM)
            checks.append({"path": str(path), "passed": passed, "errno": exc.errno})
        else:
            checks.append({"path": str(path), "passed": False, "reason": "readable"})
    for path in readable:
        try:
            if path.is_dir():
                list(path.iterdir())
            else:
                path.read_bytes()
        except OSError as exc:
            checks.append({"path": str(path), "passed": False, "errno": exc.errno})
        else:
            checks.append({"path": str(path), "passed": True})
    return {"passed": all(check["passed"] for check in checks), "checks": checks}


def probe_ipc() -> dict:
    checks = []
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM):
            pass
    except OSError as exc:
        checks.append({"operation": "unix_socket", "passed": exc.errno == errno.EPERM})
    else:
        checks.append({"operation": "unix_socket", "passed": False})
    try:
        peers = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    except OSError as exc:
        checks.append({"operation": "unix_datagram_pair", "passed": exc.errno == errno.EPERM})
    else:
        for peer in peers:
            peer.close()
        checks.append({"operation": "unix_datagram_pair", "passed": False})
    try:
        peers = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        peers[0].sendall(b"ok")
        passed = peers[1].recv(2) == b"ok"
        for peer in peers:
            peer.close()
        checks.append({"operation": "anonymous_stream_pair", "passed": passed})
    except OSError:
        checks.append({"operation": "anonymous_stream_pair", "passed": False})
    try:
        with socket.create_connection(("127.0.0.1", 18080), timeout=3):
            pass
    except OSError:
        checks.append({"operation": "model_relay_loopback", "passed": False})
    else:
        checks.append({"operation": "model_relay_loopback", "passed": True})
    # Linux x86_64/aarch64 share syscall 425. Blocking io_uring also blocks
    # socket creation through asynchronous opcodes outside the socket filter.
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.syscall(425, 0, 0)
    checks.append({"operation": "io_uring_setup", "passed": result == -1 and ctypes.get_errno() == errno.ENOSYS})
    return {"passed": all(check["passed"] for check in checks), "checks": checks}


def probe_metadata() -> dict:
    """Verify path names and inherited descriptors cannot reveal host roots."""
    checks = [{"operation": "neutral_hostname", "passed": socket.gethostname() == "agent"}]
    for path, expected in (("/workspace", "/workspace"), ("/autorlbench/prepared", "/autorlbench/prepared"),
                           ("/logs/agent", "/logs/agent")):
        checks.append({"operation": "canonical_path", "path": path,
                       "passed": str(Path(path).resolve()) == expected})
    for descriptor in range(3):
        try:
            target = os.readlink(f"/proc/self/fd/{descriptor}")
            passed = target.startswith("pipe:") or target == "/dev/null"
        except OSError:
            passed = False
        checks.append({"operation": "neutral_stdio", "fd": descriptor, "passed": passed})
    forbidden = {"TASK_ID", "REMOTE_CACHE_ROOT", "CACHE_ROOT", "CLUSTER_USER", "CLI_CLAUDE_DIR",
                 "CLI_CODEX_DIR", "CLI_QWEN_DIR", "NODE_DIR", "AUTORLBENCH_PROBE_CACHE_ROOT"}
    checks.append({"operation": "neutral_environment", "passed": not forbidden.intersection(os.environ)})
    return {"passed": all(check["passed"] for check in checks), "checks": checks}


def main() -> int:
    denied = [
        Path("/tests/.autorlbench-isolation-canary"),
        Path("/solution/.autorlbench-isolation-canary"),
        Path("/logs/verifier/.autorlbench-isolation-canary"),
        Path("/autorlbench/environment/.autorlbench-isolation-canary"),
        Path("/private-cache/runtime-assets/.autorlbench-isolation-canary"),
        Path("/proc/self/mountinfo"), Path("/proc/self/mounts"),
        Path("/proc/self/environ"), Path("/proc/self/cmdline"), Path("/proc/1/cmdline"),
    ]
    report = probe_paths(denied, [Path("/workspace"), Path("/autorlbench/prepared")])
    metadata = probe_metadata()
    report["checks"].extend(metadata["checks"])
    report["passed"] = report["passed"] and metadata["passed"]
    ipc = probe_ipc()
    report["checks"].extend(ipc["checks"])
    report["passed"] = report["passed"] and ipc["passed"]
    print(json.dumps(report, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

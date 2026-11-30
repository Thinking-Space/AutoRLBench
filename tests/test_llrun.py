"""Kernel-level llrun tests, including ABI 1 compatibility on newer kernels."""
import ctypes
import fcntl
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile

import pytest


SOURCE = Path(__file__).resolve().parents[1] / "autorlbench/runtimes/llrun.c"
LINUX = sys.platform == "linux" and platform.machine().lower() in {"x86_64", "aarch64"}


@pytest.fixture(params=[False, True], ids=["native-abi", "abi1-policy"])
def launcher(request, tmp_path):
    if not LINUX:
        pytest.skip("requires Linux x86_64/aarch64")
    libc = ctypes.CDLL(None)
    if libc.syscall(444, 0, 0, 1) < 1:
        pytest.skip("requires Landlock ABI >= 1")
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        pytest.skip("requires C compiler")
    source = SOURCE.read_text()
    if request.param:
        # Generated test build caps the queried ABI, never production.
        original = "long abi = l_create(NULL, 0, CREATE_RULESET_VERSION);"
        assert source.count(original) == 1
        source = source.replace(original, original + "\n    if (abi > 1) abi = 1;")
    path = tmp_path / "llrun.c"
    path.write_text(source)
    binary = tmp_path / "llrun"
    subprocess.run([cc, "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-O2", "-o", str(binary), str(path)], check=True)
    return binary


@pytest.fixture
def private_root():
    root = Path.home().resolve()
    broad = ("/tmp", "/var/tmp", "/usr", "/opt", "/run", "/etc", "/dev", "/sys")
    if any(root == Path(prefix) or Path(prefix) in root.parents for prefix in broad):
        pytest.skip("requires a home directory outside llrun's default allowed paths")
    with tempfile.TemporaryDirectory(prefix="llrun-probe-", dir=root) as directory:
        yield Path(directory)


def invoke(binary, code, *arguments, options=(), pass_fds=(), preexec_fn=None):
    return subprocess.run([str(binary), *options, "--", sys.executable, "-I", "-S", "-c", code, *map(str, arguments)],
                          capture_output=True, text=True, timeout=15, pass_fds=pass_fds,
                          preexec_fn=preexec_fn)


def test_readonly_paths_cannot_be_truncated_and_writable_fds_still_work(launcher, private_root, tmp_path):
    readonly = private_root / "readonly"; readonly.write_text("must remain intact")
    hidden = private_root / "hidden"; hidden.write_text("private")
    writable = tmp_path / "writable"; writable.write_text("writable content")
    code = r'''
import ctypes, errno, json, os, sys
readonly, hidden, writable = sys.argv[1:]
denied = []
for action in [lambda: os.truncate(readonly, 0), lambda: os.open(readonly, os.O_RDONLY|os.O_TRUNC),
               lambda: os.open(readonly, os.O_WRONLY|os.O_TRUNC),
               lambda: os.open(readonly, 3|os.O_TRUNC), lambda: open(hidden).read()]:
    try:
        action()
        denied.append(False)
    except OSError:
        denied.append(True)
fd = os.open(writable, os.O_WRONLY)
os.ftruncate(fd, 3)
os.close(fd)
libc = ctypes.CDLL(None, use_errno=True)
class How(ctypes.Structure):
    _fields_ = [('flags', ctypes.c_ulonglong), ('mode', ctypes.c_ulonglong), ('resolve', ctypes.c_ulonglong)]
how = How(os.O_RDONLY|os.O_TRUNC, 0, 0)
value = libc.syscall(437, -100, readonly.encode(), ctypes.byref(how), ctypes.sizeof(how))
assert value == -1 and ctypes.get_errno() == errno.ENOSYS
assert all(denied), denied
print(json.dumps(denied))
'''
    result = invoke(launcher, code, readonly, hidden, writable, options=["--ro", str(readonly)])
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [True] * 5
    assert readonly.read_text() == "must remain intact"
    assert writable.read_text() == "wri"


def test_inherited_descriptor_is_closed_above_lowered_fd_limit(launcher, private_root):
    target = private_root / "private"
    target.write_text("private bytes")
    with target.open("r+b") as stream:
        high = fcntl.fcntl(stream.fileno(), fcntl.F_DUPFD, 128)
        try:
            code = r'''
import errno, os, sys
try:
    os.ftruncate(int(sys.argv[1]), 0)
except OSError as error:
    assert error.errno == errno.EBADF
else:
    raise AssertionError('inherited private fd remained writable')
'''
            result = invoke(launcher, code, high, pass_fds=[high],
                            preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64)))
            assert result.returncode == 0, result.stderr
        finally:
            os.close(high)
    assert target.read_text() == "private bytes"


def test_standard_descriptors_must_not_be_regular_files(launcher, tmp_path):
    """The launcher cannot safely revoke content already reachable through 0–2."""
    output = tmp_path / "captured-output"
    with output.open("wb") as regular_stdout:
        result = subprocess.run(
            [str(launcher), "--", sys.executable, "-I", "-S", "-c", "raise SystemExit(0)"],
            stdin=subprocess.DEVNULL, stdout=regular_stdout, stderr=subprocess.PIPE,
            text=False, timeout=15,
        )
    assert result.returncode == 98, result.stderr
    assert output.read_bytes() == b""


def test_named_fifo_is_not_accepted_as_a_standard_descriptor(launcher, tmp_path):
    fifo = tmp_path / "input.fifo"
    os.mkfifo(fifo)
    with fifo.open("r+b", buffering=0) as stream:
        result = subprocess.run(
            [str(launcher), "--", sys.executable, "-I", "-S", "-c", "raise SystemExit(0)"],
            stdin=stream, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            text=False, timeout=15,
        )
    assert result.returncode == 98, result.stderr


def test_fork_threads_and_anonymous_ipc_survive_but_escape_syscalls_fail(launcher):
    code = r'''
import ctypes, errno, os, platform, socket, subprocess, sys, threading
values = []
thread = threading.Thread(target=lambda: values.append(42)); thread.start(); thread.join()
assert values == [42]
child = os.fork()
if child == 0:
    os._exit(0)
assert os.waitpid(child, 0)[1] == 0
assert subprocess.check_output([sys.executable, '-I', '-S', '-c', "print('child')"]).strip() == b'child'
left, right = socket.socketpair()
left.sendall(b'ok'); assert right.recv(2) == b'ok'
left.close(); right.close()
try:
    socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
except OSError as error:
    assert error.errno == errno.EPERM
else:
    raise AssertionError('pathname UNIX sockets were allowed')
libc = ctypes.CDLL(None, use_errno=True)
common = [424, 426, 427, 428, 429, 430, 431, 432, 433, 434, 438, 440, 442, 457, 458]
native = [165, 166, 155, 161, 308, 272, 101, 310, 311, 304, 303] if platform.machine() == 'x86_64' else [40, 39, 41, 51, 268, 97, 117, 270, 271, 265, 264]
for number in common + native:
    assert libc.syscall(number, 0, 0, 0, 0, 0, 0) == -1 and ctypes.get_errno() == errno.EPERM, number
for number in [425, 435, 437]:
    assert libc.syscall(number, 0, 0, 0, 0, 0, 0) == -1 and ctypes.get_errno() == errno.ENOSYS, number
ioctl = 16 if platform.machine() == 'x86_64' else 29
for request in [0x5412, 0x541c]:
    assert libc.syscall(ioctl, -1, request, 0) == -1 and ctypes.get_errno() == errno.EPERM, request
clone = 56 if platform.machine() == 'x86_64' else 220
assert libc.syscall(clone, 0x10000000, 0, 0, 0, 0) == -1 and ctypes.get_errno() == errno.EPERM
print('fork, threads, pipes, and namespace policy passed')
'''
    result = invoke(launcher, code)
    assert result.returncode == 0, result.stderr

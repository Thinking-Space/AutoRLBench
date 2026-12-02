"""Fail-closed Linux launcher for code submitted to a grader.

Use ``subprocess.run(**sandbox_command([sys.executable, '-c', code],
write_paths=[scratch], cwd=scratch), input=..., timeout=...)``. Only public
inputs belong in explicitly allowed paths or stdin. Compare outputs in the
parent; assertions or expected answers inside the submitted process are unsafe.

This file is standalone and may be copied into a verifier. Exit status 90 means
isolation setup failed and MUST be treated as an infrastructure error, not a
wrong answer. Linux x86_64/aarch64 and Landlock ABI >= 3 are required. There is
no unsandboxed fallback. Resource/time/output limits remain the caller's job.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import glob
import json
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import stat
import sys
import sysconfig


ISOLATION_FAILURE = 90
_PRIVATE = tuple(Path(p) for p in (
    "/proc", "/sys", "/tests", "/solution", "/workspace", "/autorlbench", "/logs",
))
_BROAD = frozenset(("/", "/tmp", "/var", "/var/tmp", "/home", "/root", "/run",
                    "/etc", "/usr", "/usr/local", "/lib", "/lib64", "/opt", "/dev"))
_FS_ALL = (1 << 15) - 1  # ABI 3 includes REFER and TRUNCATE.
_FS_READ = (1 << 0) | (1 << 2) | (1 << 3)
_FILE_ACCESS = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 14)
_DECISION_ALLOW = 0x7FFF0000
_DECISION_DENY = 0x00050000 | errno.EPERM
_DECISION_KILL = 0x80000000


def _path(value, *, directory=False):
    original = Path(value).absolute()
    result = original.resolve(strict=True)
    for candidate in (original, result):
        if str(candidate) in _BROAD or any(
            candidate == private or private in candidate.parents or candidate in private.parents
            for private in _PRIVATE
        ):
            raise ValueError("private or overly broad sandbox path")
    if directory and (not result.is_dir() or original.is_symlink()):
        raise ValueError("write paths must be dedicated real scratch directories")
    if directory and any(part in {"bin", "sbin", "lib", "lib64", "site-packages", "dist-packages"}
                         for part in result.parts):
        raise ValueError("runtime directories cannot be writable scratch")
    return result


def _environment(env, cwd):
    clean = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
             "HOME": cwd, "TMPDIR": cwd, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    for key, value in (env or {}).items():
        if not isinstance(key, str) or not isinstance(value, str) or "\0" in key + value:
            raise ValueError("sandbox environment must contain string pairs")
        if key.startswith(("PYTHON", "LD_", "DYLD_")) or key in {
            "GCONV_PATH", "LOCPATH", "BASH_ENV", "ENV", "GLIBC_TUNABLES",
        }:
            raise ValueError("runtime injection environment variable is forbidden")
        clean[key] = value
    return clean


def sandbox_command(command, *, read_paths=(), write_paths=(), env=None, cwd=None):
    """Return subprocess keyword arguments; never inherit the grader environment.

    Caller-supplied read paths are public inputs. Write paths must be fresh,
    dedicated scratch directories. The root launcher changes their owner to
    nobody (65534), but does not recursively change input files. Scratch parents
    must permit traversal by that UID. Do not pass shell=True or extra file
    descriptors, and check exit status 90 before interpreting candidate output.
    """
    if not command or isinstance(command, (str, bytes)):
        raise ValueError("command must be a nonempty argument list")
    command = [os.fspath(value) for value in command]
    if any("\0" in value for value in command):
        raise ValueError("NUL in command")
    reads = [str(_path(value)) for value in read_paths]
    writes = [str(_path(value, directory=True)) for value in write_paths]
    workdir = str(_path(cwd, directory=True)) if cwd is not None else (writes[0] if writes else "/")
    if workdir != "/" and not any(Path(p) == Path(workdir) or Path(p) in Path(workdir).parents for p in writes):
        raise ValueError("cwd must be inside a dedicated writable scratch directory")
    child_env = _environment(env, workdir)
    config = {"read_paths": reads, "write_paths": writes, "env": child_env, "cwd": workdir}
    return {
        "args": [sys.executable, "-I", "-S", str(Path(__file__).resolve()),
                 "--config", json.dumps(config, separators=(",", ":")), "--", *command],
        "env": _environment(None, workdir),
        "close_fds": True,
    }


class _Ruleset(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class _Filter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte),
                ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint32)]


class _Program(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ushort), ("filter", ctypes.POINTER(_Filter))]


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc


def _checked(result, operation):
    if result < 0:
        raise OSError(ctypes.get_errno(), operation)
    return result


def landlock_abi():
    """Return the available ABI without relaxing the eventual admission gate."""
    if sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "aarch64"}:
        return 0
    return max(0, _libc().syscall(444, 0, 0, 1))


def _runtime_reads(executable):
    """Allow stdlib and native libraries, never an entire installation prefix."""
    paths = {executable}
    roots = {Path(sysconfig.get_path(key)).resolve() for key in ("stdlib", "platstdlib")}
    roots.add(Path(os.__file__).resolve().parent)
    standard_modules = sys.stdlib_module_names
    for root in roots:
        _path(root)
        for child in root.iterdir():
            name = child.name[:-3] if child.name.endswith(".py") else child.name
            if child.name == "lib-dynload" or name in standard_modules:
                paths.add(_path(child))
    # Loading site or .pth files is disabled by -S. Native extension imports
    # still need their ELF dependencies; grant individual shared objects only.
    triplet = "x86_64-linux-gnu" if platform.machine().lower() == "x86_64" else "aarch64-linux-gnu"
    for directory in ("/lib", "/lib64", "/usr/lib", "/usr/lib64", "/usr/local/lib",
                      "/lib/" + triplet, "/usr/lib/" + triplet):
        for filename in glob.glob(directory + "/*.so*"):
            path = Path(filename)
            if path.is_file():
                paths.add(_path(path))
    if Path("/etc/ld.so.cache").is_file():
        paths.add(Path("/etc/ld.so.cache"))
    return paths


def _filesystem(libc, reads, writes):
    if landlock_abi() < 3:
        raise RuntimeError("Landlock ABI >= 3 is required")
    attr = _Ruleset(_FS_ALL)
    ruleset = _checked(libc.syscall(444, ctypes.byref(attr), ctypes.sizeof(attr), 0), "create Landlock ruleset")
    try:
        for path, access in [*( (p, _FS_READ) for p in reads ), *( (p, _FS_ALL) for p in writes )]:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                if not stat.S_ISDIR(os.fstat(fd).st_mode):
                    access &= _FILE_ACCESS
                rule = _PathRule(access, fd)
                _checked(libc.syscall(445, ruleset, 1, ctypes.byref(rule), 0), "add Landlock path")
            finally:
                os.close(fd)
        _checked(libc.prctl(38, 1, 0, 0, 0), "no_new_privs")
        _checked(libc.syscall(446, ruleset, 0), "restrict Landlock")
    finally:
        os.close(ruleset)


def _drop_privileges(libc, scratch):
    root = os.geteuid() == 0
    if root:
        for path in scratch:
            os.chown(path, 65534, 65534, follow_symlinks=False)
            os.chmod(path, 0o700, follow_symlinks=False)
        os.setgroups([])
    # Clear ambient capabilities before changing credentials.
    _checked(libc.prctl(47, 4, 0, 0, 0), "clear ambient capabilities")
    for capability in range(64):
        present = libc.prctl(23, capability, 0, 0, 0)
        if present < 0 and ctypes.get_errno() == errno.EINVAL:
            break
        _checked(present, "read capability bounding set")
        if present:
            result = libc.prctl(24, capability, 0, 0, 0)
            # An ordinary unprivileged process cannot edit its inherited
            # bounding set. Empty permitted/inheritable/ambient sets plus
            # no_new_privs prevent regaining any member on exec.
            if result < 0 and (root or ctypes.get_errno() != errno.EPERM):
                _checked(result, "drop capability bounding set")
    if root:
        os.setresgid(65534, 65534, 65534)
        os.setresuid(65534, 65534, 65534)

    class Header(ctypes.Structure):
        _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]

    class Data(ctypes.Structure):
        _fields_ = [("effective", ctypes.c_uint32), ("permitted", ctypes.c_uint32), ("inheritable", ctypes.c_uint32)]

    header, data = Header(0x20080522, 0), (Data * 2)()
    _checked(libc.capset(ctypes.byref(header), ctypes.byref(data)), "clear capabilities")
    _checked(libc.prctl(38, 1, 0, 0, 0), "no_new_privs")
    _checked(libc.prctl(4, 0, 0, 0, 0), "disable dumpability")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _seccomp(libc):
    # Deny all socket operations (including UNIX sockets), tracing, cross-PID
    # memory/fd access, host IPC, namespaces and mount API, and kernel modules.
    # Candidate programs are single-process: denying fork/clone also prevents
    # descendants from escaping subprocess timeout or retaining output pipes.
    arch = platform.machine().lower()
    if arch == "x86_64":
        audit_arch = 0xC000003E
        denied = {29, 30, 31, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
                  56, 57, 58, 62, 64, 65, 66, 67, 68, 69, 70, 71, 89, 90, 91, 92, 93, 94,
                  101, 155, 161, 165, 166, 169, 175, 176,
                  *range(188, 200), 200, 234, 246, 248, 249, 250, 260, 267, 268,
                  272, 288, 298, 299, 303, 304, 307, 308,
                  310, 311, 312, 313, 321, 323, 424, 425, 426, 427, 428, 429, 430, 431,
                  432, 433, 434, 435, 438, 440, 442, 452}
    elif arch == "aarch64":
        audit_arch = 0xC00000B7
        denied = {*range(5, 17), 39, 40, 41, 51, 52, 53, 54, 55, 78,
                  97, 104, 105, 106, 117, 129, 130, 131, 142,
                  186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197,
                  198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209,
                  210, 211, 212, 219, 220, 224, 225, 241, 242, 243, 265, 268, 269,
                  270, 271, 272, 273, 280, 282, 424, 425, 426, 427, 428, 429,
                  430, 431, 432, 433, 434, 435, 438, 440, 442, 452}
    else:
        raise RuntimeError("unsupported Linux syscall architecture")
    code = [
        (0x20, 0, 0, 4), (0x15, 1, 0, audit_arch), (0x06, 0, 0, _DECISION_KILL),
        (0x20, 0, 0, 0), (0x45, 0, 1, 0x40000000), (0x06, 0, 0, _DECISION_KILL),
    ]
    for number in sorted(denied):
        code.extend(((0x15, 0, 1, number), (0x06, 0, 0, _DECISION_DENY)))
    code.append((0x06, 0, 0, _DECISION_ALLOW))
    instructions = (_Filter * len(code))(*(_Filter(*row) for row in code))
    program = _Program(len(instructions), instructions)
    _checked(libc.prctl(22, 2, ctypes.byref(program), 0, 0), "install seccomp")


def _close_descriptors(libc):
    # ABI >=3 kernels implement close_range. Do not trust an attacker-lowered
    # RLIMIT_NOFILE when closing inherited fds above that limit.
    result = libc.syscall(436, 3, ctypes.c_uint(0xFFFFFFFF), 0)
    if result < 0:
        for name in os.listdir("/proc/self/fd"):
            fd = int(name)
            if fd > 2:
                try:
                    os.close(fd)
                except OSError as error:
                    if error.errno != errno.EBADF:
                        raise


def _launch(config, command):
    if sys.platform != "linux" or landlock_abi() < 3:
        raise RuntimeError("Linux with Landlock ABI >= 3 is required")
    reads = {_path(value) for value in config.get("read_paths", [])}
    writes = {_path(value, directory=True) for value in config.get("write_paths", [])}
    cwd = config.get("cwd", "/")
    if cwd != "/" and not any(Path(cwd) == p or p in Path(cwd).parents for p in writes):
        raise ValueError("cwd outside scratch")
    env = _environment(config.get("env"), cwd)
    target = shutil.which(command[0], path="/usr/local/bin:/usr/bin:/bin")
    if not target:
        raise ValueError("sandbox executable not found")
    executable = _path(target)
    command[0] = str(executable)
    if re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", executable.name):
        command[1:1] = ["-I", "-S"]
    reads |= _runtime_reads(executable)
    if any(p == executable or p in executable.parents for p in writes):
        raise ValueError("sandbox executable cannot be inside writable scratch")
    for device in ("/dev/null", "/dev/zero", "/dev/urandom"):
        if Path(device).exists():
            reads.add(Path(device))
    libc = _libc()
    _drop_privileges(libc, writes)
    os.chdir(cwd)
    _filesystem(libc, reads, writes)
    _close_descriptors(libc)
    _seccomp(libc)
    os.execve(executable, command, env)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    try:
        if not command:
            raise ValueError("command is required")
        _launch(json.loads(args.config), command)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
        print("graded-code isolation failed: " + str(error), file=sys.stderr)
        return ISOLATION_FAILURE


if __name__ == "__main__":
    raise SystemExit(main())

"""Read-only public Python runtime for the unchanged Linux graded-code sandbox.

The sandbox grants individual modules but not READ_DIR on the original stdlib
root. Its FileFinder therefore needs a separate, explicitly readable directory.
This directory contains only verified interpreter/stdlib bytes, never verifier
code, answers, site packages, credentials, or an entire installation prefix.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.machinery
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import struct
import subprocess
import sys
import sysconfig
import time

MAX_BYTES = 128 * 1024**2
MAX_FILE_BYTES = 64 * 1024**2
MAX_FILES = 6000
MAX_ELF_FILES = 256
ELF_SECONDS = 20
EXCLUDED = frozenset({
    "site-packages", "dist-packages", "__pycache__", "test", "tests",
    "sitecustomize.py", "usercustomize.py", ".DS_Store",
})
PUBLIC_IMPORTS = (
    "ast", "binascii", "contextlib", "ctypes", "hashlib", "json", "math",
    "os", "platform", "random", "resource", "selectors", "socket",
    "statistics", "struct", "subprocess", "sysconfig", "types",
)


class RuntimeUnavailable(RuntimeError):
    """Trusted initialization failed; this is infrastructure, never a wrong answer."""


def require(condition, reason):
    if not condition:
        raise RuntimeUnavailable(reason)


def _digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(64 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _identity(value):
    return (value.st_dev, value.st_ino, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns)


def _regular(path):
    value = path.stat(follow_symlinks=False)
    require(stat.S_ISREG(value.st_mode), "runtime source is not a regular file")
    require(value.st_size <= MAX_FILE_BYTES, "runtime file byte limit exceeded")
    return value


def _source(path, root):
    require(not path.is_symlink(), "selected stdlib source is a link")
    resolved = path.resolve(strict=True)
    require(resolved == root or root in resolved.parents,
            "stdlib source link escapes its public root")
    _regular(resolved)
    return resolved


def _stdlib_sources(root, names, suffixes, config_name):
    """Select stdlib Python source and named native modules; no package installs."""
    root = root.resolve(strict=True)
    require(root.is_dir(), "stdlib root is unavailable")
    selected = {}
    for child in sorted(root.iterdir()):
        if child.name in EXCLUDED or child.name.startswith("."):
            continue
        if child.name.endswith(".py") and child.stem in names:
            selected[Path(child.name)] = _source(child, root)
        elif child.name in names and child.is_dir():
            require(not child.is_symlink(), "stdlib package directory is a link")
            for directory, directories, files in os.walk(child, followlinks=False):
                current = Path(directory)
                for name in list(directories):
                    if name in EXCLUDED or name.startswith("."):
                        directories.remove(name)
                    else:
                        require(not (current/name).is_symlink(),
                                "stdlib nested directory is a link")
                for name in sorted(files):
                    if name in EXCLUDED or name.startswith(".") or not name.endswith(".py"):
                        continue
                    source = current/name
                    selected[source.relative_to(root)] = _source(source, root)
    native = root/"lib-dynload"
    if native.exists():
        require(native.is_dir() and not native.is_symlink(),
                "stdlib native directory is redirected")
        for child in sorted(native.iterdir()):
            for suffix in suffixes:
                if child.name.endswith(suffix) and child.name[:-len(suffix)] in names:
                    selected[child.relative_to(root)] = _source(child, root)
                    break
    require(re.fullmatch(r"_sysconfigdata_[A-Za-z0-9_-]+", config_name) is not None,
            "platform sysconfig module name is invalid")
    config = root/(config_name+".py")
    selected[Path(config.name)] = _source(config, root)
    require(Path("encodings/__init__.py") in selected and Path("json/__init__.py") in selected,
            "required public stdlib sources are unavailable")
    return selected


def _elf_machine(path):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        require(stat.S_ISREG(os.fstat(fd).st_mode), "ELF source is not regular")
        header = os.read(fd, 64)
    finally:
        os.close(fd)
    require(len(header) == 64 and header[:4] == b"\x7fELF"
            and header[4] == 2 and header[5] == 1,
            "runtime requires a little-endian ELF64 executable/library")
    return struct.unpack_from("<H", header, 18)[0]


def _ldd(path, deadline):
    remaining = deadline-time.monotonic()
    require(remaining > 0, "ELF dependency discovery time limit exceeded")
    result = subprocess.run(
        ["/usr/bin/ldd", str(path)],
        env={"PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C"},
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        timeout=min(5, remaining), check=False,
    )
    require(len(result.stdout) <= 128*1024, "ELF dependency output limit exceeded")
    output = result.stdout.decode("utf-8", "strict")
    if output.strip() in {"statically linked", "not a dynamic executable"}:
        return [], []
    require(result.returncode == 0, "ELF dependency discovery failed")
    dependencies, missing = [], []
    for line in output.splitlines():
        line = line.strip()
        if not line or line.startswith("linux-vdso.so."):
            continue
        match = re.fullmatch(r"([A-Za-z0-9_+.-]+)\s+=>\s+(/\S+)\s+\(0x[0-9a-fA-F]+\)", line)
        if match:
            dependencies.append((match[1], Path(match[2])))
            continue
        match = re.fullmatch(r"([A-Za-z0-9_+.-]+)\s+=>\s+not found", line)
        if match:
            missing.append(match[1])
            continue
        match = re.fullmatch(r"(/\S+)\s+\(0x[0-9a-fA-F]+\)", line)
        require(match is not None, "unrecognized ELF dependency record")
        dependencies.append((Path(match[1]).name, Path(match[1])))
    return dependencies, missing


def _facts():
    require(sys.platform == "linux", "public runtime requires Linux")
    machine = {"x86_64": 62, "aarch64": 183}.get(platform.machine())
    require(machine is not None, "public runtime architecture is unsupported")
    require(sys.platlibdir in {"lib", "lib64"}, "Python platform library layout is unsupported")
    root = Path(sysconfig.get_path("stdlib")).resolve(strict=True)
    executable = Path(sys._base_executable).resolve(strict=True)
    _regular(executable)
    require(_elf_machine(executable) == machine, "base interpreter ELF architecture differs")
    return {
        "stdlib": root, "executable": executable, "machine": machine,
        "names": sys.stdlib_module_names, "suffixes": tuple(importlib.machinery.EXTENSION_SUFFIXES),
        "config_name": sysconfig._get_sysconfigdata_name(),
        "version": tuple(sys.version_info[:3]), "platlibdir": sys.platlibdir,
        "source_prefix": Path(sys.base_prefix).resolve(strict=True),
    }


def _plan(facts):
    stdlib = _stdlib_sources(facts["stdlib"], facts["names"], facts["suffixes"],
                             facts["config_name"])
    version = "python%d.%d" % facts["version"][:2]
    stdlib_destination = Path(facts["platlibdir"])/version
    plan = {Path("bin")/version: facts["executable"]}
    plan.update({stdlib_destination/relative: source for relative, source in stdlib.items()})
    native = [source for relative, source in stdlib.items()
              if relative.parts[0] == "lib-dynload"]
    require(len(native)+1 <= MAX_ELF_FILES, "ELF file count limit exceeded")
    roots = [Path(value).resolve() for value in (
        "/lib", "/lib64", "/usr/lib", "/usr/lib64", "/usr/local/lib",
    ) if Path(value).is_dir()]
    roots.append((facts["source_prefix"]/facts["platlibdir"]).resolve(strict=True))
    reads, unresolved = set(), []
    deadline = time.monotonic()+ELF_SECONDS
    for executable in [facts["executable"], *native]:
        require(_elf_machine(executable) == facts["machine"], "stdlib ELF architecture differs")
        dependencies, missing = _ldd(executable, deadline)
        # Optional stdlib extensions may be unavailable in the original image.
        # The interpreter itself must resolve fully; admission checks worker imports.
        require(not missing or executable != facts["executable"],
                "base interpreter has unresolved ELF dependencies")
        unresolved.extend(missing)
        for name, path in dependencies:
            resolved = path.resolve(strict=True)
            allowed = [root for root in roots if root in resolved.parents]
            require(allowed,
                    "ELF dependency escapes public system/base libraries")
            require(not name.startswith(".") and all(
                not any(part in EXCLUDED or part.startswith(".")
                        for part in resolved.relative_to(root).parts)
                for root in allowed
            ), "ELF dependency is inside a hidden or third-party directory")
            _regular(resolved)
            require(_elf_machine(resolved) == facts["machine"], "ELF dependency architecture differs")
            reads.add(resolved)
            destination = Path(facts["platlibdir"])/name
            if destination in plan:
                require(_digest(plan[destination]) == _digest(resolved),
                        "ELF dependency name collision")
            else:
                plan[destination] = resolved
    require(len(plan) <= MAX_FILES, "runtime file count limit exceeded")
    total = sum(_regular(source).st_size for source in plan.values())
    require(total <= MAX_BYTES, "runtime total byte limit exceeded")
    return plan, stdlib_destination, reads, sorted(set(unresolved)), total


def _copy_verified(source, destination, executable=False):
    before = _regular(source)
    fd = os.open(source, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        require(_identity(os.fstat(fd)) == _identity(before), "runtime source changed before copying")
        value = hashlib.sha256()
        copied = 0
        with destination.open("xb") as output:
            while True:
                block = os.read(fd, 64*1024)
                if not block:
                    break
                copied += len(block)
                require(copied <= before.st_size, "runtime source grew while copying")
                value.update(block)
                output.write(block)
        require(copied == before.st_size
                and _identity(os.fstat(fd)) == _identity(before)
                and _identity(source.stat(follow_symlinks=False)) == _identity(before),
                "runtime source changed while copying")
        # Re-read the same bound source descriptor as well as the destination.
        os.lseek(fd, 0, os.SEEK_SET)
        after = hashlib.sha256()
        for block in iter(lambda: os.read(fd, 64*1024), b""):
            after.update(block)
        require(after.hexdigest() == value.hexdigest()
                and _identity(os.fstat(fd)) == _identity(before)
                and _digest(destination) == value.hexdigest(),
                "runtime copy byte verification failed")
    finally:
        os.close(fd)
    destination.chmod(0o555 if executable else 0o444)
    return {"bytes": copied, "sha256": value.hexdigest()}


class PublicRuntime:
    def __init__(self, root, stdlib, executable, libraries, summary, manifest, directories):
        self.root, self.stdlib, self.executable = root, stdlib, executable
        self.libraries, self.summary = tuple(sorted(libraries)), summary
        self.manifest = manifest
        self.directories = frozenset(directories)
        value = root.stat(follow_symlinks=False)
        self.root_identity = (value.st_dev, value.st_ino)

    def verify(self):
        """Verify immutable runtime bytes before and after submitted execution."""
        value = self.root.stat(follow_symlinks=False)
        require(stat.S_ISDIR(value.st_mode)
                and (value.st_dev, value.st_ino) == self.root_identity,
                "public runtime root identity changed")
        observed, observed_directories = set(), set()
        for directory, directories, files in os.walk(self.root):
            require(stat.S_IMODE(Path(directory).stat().st_mode) == 0o555
                    and not Path(directory).is_symlink(),
                    "public runtime directory is no longer read-only")
            require(not any((Path(directory)/name).is_symlink() for name in directories),
                    "public runtime contains a directory link")
            observed_directories.add(str(Path(directory).relative_to(self.root)))
            observed.update(str(Path(directory, name).relative_to(self.root)) for name in files)
        require(observed_directories == self.directories, "public runtime directory inventory changed")
        require(observed == set(self.manifest), "public runtime file inventory changed")
        for relative, expected in self.manifest.items():
            path = self.root/relative
            require(not path.is_symlink(), "public runtime file became a link")
            value = _regular(path)
            require(value.st_size == expected["bytes"]
                    and stat.S_IMODE(value.st_mode) == (0o555 if Path(relative).parts[0] == "bin" else 0o444)
                    and _digest(path) == expected["sha256"],
                    "public runtime bytes changed")
        require(not self.root.is_symlink(), "public runtime root became a link")

    def command(self, sandbox, code, scratch, arguments=()):
        command = sandbox.sandbox_command(
            [str(self.executable), "-I", "-S", "-B", "-c", code, *arguments],
            read_paths=[self.stdlib, *self.libraries],
            write_paths=[scratch], cwd=scratch,
        )
        command["args"].insert(1, "-B")
        return command


@contextmanager
def public_runtime(run_root):
    """Construct once per grading context; only our own tree is cleaned up."""
    root = run_root/"public_python"
    created = False
    runtime = None
    parent_locked = False
    root_fd, root_identity = None, None
    parent_mode = stat.S_IMODE(run_root.stat(follow_symlinks=False).st_mode)
    require(not run_root.is_symlink() and run_root.resolve(strict=True) == run_root
            and run_root.stat().st_uid == os.geteuid(),
            "public runtime parent is not a fresh trusted real directory")
    parent_fd = os.open(run_root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)

    def cleanup():
        try:
            if parent_locked:
                os.fchmod(parent_fd, parent_mode)
            if created:
                value = os.stat(root.name, dir_fd=parent_fd, follow_symlinks=False)
                require(stat.S_ISDIR(value.st_mode)
                        and (value.st_dev, value.st_ino) == root_identity,
                        "refusing cleanup of a replaced public runtime root")
                require(shutil.rmtree.avoids_symlink_attacks,
                        "safe descriptor-based runtime cleanup is unavailable")
                if root_fd is not None:
                    for _, _, _, directory_fd in os.fwalk(
                            ".", topdown=False, follow_symlinks=False, dir_fd=root_fd):
                        os.fchmod(directory_fd, 0o755)
                shutil.rmtree(root.name, dir_fd=parent_fd)
        finally:
            if root_fd is not None:
                os.close(root_fd)
            os.close(parent_fd)

    try:
        facts = _facts()
        plan, stdlib, original_libraries, unresolved, expected_bytes = _plan(facts)
        root.mkdir(mode=0o755)  # exclusive: no existing runtime is repaired/reused
        created = True
        value = root.stat(follow_symlinks=False)
        root_identity = (value.st_dev, value.st_ino)
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
        manifest = {}
        for relative, source in sorted(plan.items()):
            destination = root/relative
            destination.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
            manifest[str(relative)] = _copy_verified(source, destination, relative.parts[0] == "bin")
        require(sum(item["bytes"] for item in manifest.values()) == expected_bytes,
                "runtime copy total differs from its plan")
        directories = [Path(directory) for directory, _, _ in os.walk(root)]
        directory_manifest = [str(directory.relative_to(root)) for directory in directories]
        for directory in reversed(directories):
            directory.chmod(0o555)
        raw_manifest = json.dumps({"files": manifest, "directories": sorted(directory_manifest)},
                                  sort_keys=True, separators=(",", ":")).encode()
        summary = {"status": "verified_public_stdlib_copy", "files": len(manifest),
                   "bytes": expected_bytes, "byte_limit": MAX_BYTES,
                   "python_version": list(facts["version"]),
                   "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
                   "unavailable_optional_library_names": unresolved}
        # The source/copy manifest stays outside every candidate read path.
        with (run_root/"runtime_manifest.private.json").open("x") as output:
            json.dump({"summary": summary, "files": manifest,
                       "directories": sorted(directory_manifest)}, output, sort_keys=True)
            output.write("\n")
        libraries = original_libraries | {
            root/relative for relative in plan if relative.parts[0] != "bin"
            and stdlib not in relative.parents
        }
        executable = root/"bin"/("python%d.%d" % facts["version"][:2])
        run_root.chmod(0o555)
        parent_locked = True
        built = PublicRuntime(root, root/stdlib, executable, libraries, summary, manifest,
                              directory_manifest)
        built.verify()
        runtime = built
    except RuntimeUnavailable:
        raise
    except (OSError, ValueError, subprocess.SubprocessError, AttributeError) as error:
        raise RuntimeUnavailable("public stdlib runtime setup failed: "+type(error).__name__) from error
    finally:
        if runtime is None:
            cleanup()
    # Candidate exceptions must retain their original grading classification.
    try:
        yield runtime
    finally:
        cleanup()


ADMISSION = r'''
import ast,binascii,contextlib,ctypes,hashlib,json,math,os,platform,random,resource
import selectors,socket,statistics,struct,subprocess,sys,sysconfig,types
from pathlib import Path
expected=json.loads(sys.argv[1])
assert list(sys.version_info[:3])==expected['version']
assert sys.flags.isolated==1 and sys.flags.no_site==1 and sys.dont_write_bytecode
assert 'site' not in sys.modules and os.getuid()==expected['uid']
assert Path(sys.executable).resolve()==Path(expected['executable'])
assert Path(sys.prefix).resolve()==Path(expected['prefix'])
assert Path(sys.base_prefix).resolve()==Path(expected['prefix'])
for module in (contextlib,ctypes,json,sysconfig):
    assert Path(expected['stdlib']) in Path(module.__file__).resolve().parents
assert Path(sysconfig.get_path('stdlib')).resolve()==Path(expected['stdlib'])
assert ctypes.CDLL(None).prctl(39,0,0,0,0)==1
assert json.loads(json.dumps({'answer':math.fsum([1.,2.])}))['answer']==3.
assert eval(compile('1+2','public-runtime-admission','eval'))==3
print(json.dumps({'status':'trusted_public_runtime_initialized'}))
'''


def positive_admission(runtime, sandbox, scratch, run_bounded):
    """Run fixed public initialization before any submitted source is executed."""
    expected = json.dumps({
        "version": runtime.summary["python_version"],
        "uid": 65534 if os.geteuid() == 0 else os.getuid(),
        "prefix": str(runtime.root), "stdlib": str(runtime.stdlib),
        "executable": str(runtime.executable),
    }, separators=(",", ":"))
    try:
        runtime.verify()
        command = runtime.command(sandbox, ADMISSION, scratch, (expected,))
        observed = json.loads(run_bounded(command, b""))
        require(observed == {"status": "trusted_public_runtime_initialized"},
                "trusted public runtime admission output differs")
        runtime.verify()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        raise RuntimeUnavailable("trusted public runtime initialization failed") from error
    return {"status": "passed", "scope": "same sandbox and public Python dependencies"}

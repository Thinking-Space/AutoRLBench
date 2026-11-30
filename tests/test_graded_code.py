import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from autorlbench.runtimes.graded_code import ISOLATION_FAILURE, _Program, _seccomp, landlock_abi, sandbox_command


class GradedCodeCommandTests(unittest.TestCase):
    def test_launcher_uses_isolated_python_clean_environment_and_closed_descriptors(self):
        with tempfile.TemporaryDirectory() as scratch, patch.dict(os.environ, {"SECRET_CANARY": "private"}):
            command = sandbox_command([sys.executable, "-c", "print(1)"], write_paths=[scratch], cwd=scratch)
            self.assertEqual(command["args"][1:3], ["-I", "-S"])
            self.assertTrue(command["close_fds"])
            self.assertNotIn("SECRET_CANARY", command["env"])
            config = json.loads(command["args"][command["args"].index("--config") + 1])
            self.assertNotIn("SECRET_CANARY", config["env"])

    def test_private_and_parent_paths_are_never_allowlisted(self):
        for path in ("/", "/tmp", "/usr", "/proc", "/etc", "/tests", "/workspace", "/autorlbench/prepared"):
            with self.subTest(path=path), self.assertRaises((ValueError, FileNotFoundError)):
                sandbox_command([sys.executable, "-c", "pass"], read_paths=[path])

    def test_runtime_injection_environment_is_rejected(self):
        for name in ("PYTHONPATH", "PYTHONHOME", "LD_PRELOAD", "LD_LIBRARY_PATH", "GCONV_PATH"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                sandbox_command([sys.executable, "-c", "pass"], env={name: "/private"})

    def test_cwd_cannot_retain_access_to_grader_directory(self):
        with tempfile.TemporaryDirectory() as scratch:
            with self.assertRaisesRegex(ValueError, "cwd must be inside"):
                sandbox_command([sys.executable, "-c", "pass"], cwd=scratch)

    def test_generated_filter_denies_security_syscalls_on_both_architectures(self):
        class Capture:
            def prctl(self, _option, _mode, pointer, *_rest):
                program = ctypes.cast(pointer, ctypes.POINTER(_Program)).contents
                self.instructions = [
                    (row.code, row.jt, row.jf, row.k)
                    for row in program.filter[:program.length]
                ]
                return 0

        def evaluate(instructions, arch, syscall):
            accumulator, pc = 0, 0
            while True:
                code, jt, jf, constant = instructions[pc]
                pc += 1
                if code == 0x20:
                    accumulator = {0: syscall, 4: arch}[constant]
                elif code == 0x15:
                    pc += jt if accumulator == constant else jf
                elif code == 0x45:
                    pc += jt if accumulator & constant else jf
                elif code == 0x06:
                    return constant
                else:
                    self.fail("unexpected BPF instruction")

        for machine, arch, forbidden in (
            ("x86_64", 0xC000003E, [41, 42, 53, 56, 57, 58, 101, 165, 272, 310, 311, 425, 426, 427, 435, 438]),
            ("aarch64", 0xC00000B7, [198, 199, 203, 220, 117, 40, 97, 270, 271, 425, 426, 427, 435, 438]),
        ):
            libc = Capture()
            with patch("autorlbench.runtimes.graded_code.platform.machine", return_value=machine):
                _seccomp(libc)
            for number in forbidden:
                self.assertEqual(evaluate(libc.instructions, arch, number), 0x00050001, (machine, number))
            self.assertEqual(evaluate(libc.instructions, arch ^ 1, 0), 0x80000000)
            self.assertEqual(evaluate(libc.instructions, arch, 0x40000000), 0x80000000)
            self.assertEqual(evaluate(libc.instructions, arch, 60 if machine == "x86_64" else 93), 0x7FFF0000)

    @unittest.skipIf(sys.platform == "linux", "non-Linux failure path")
    def test_unsupported_platform_fails_before_candidate_runs(self):
        result = subprocess.run(**sandbox_command([sys.executable, "-c", "print('UNSAFE')"]),
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, ISOLATION_FAILURE)
        self.assertNotIn("UNSAFE", result.stdout)


@unittest.skipUnless(landlock_abi() >= 3, "requires Linux x86_64/aarch64 with Landlock ABI >= 3")
class GradedCodeKernelTests(unittest.TestCase):
    def run_candidate(self, code, scratch, *arguments):
        result = subprocess.run(
            **sandbox_command([sys.executable, "-c", code, *arguments], write_paths=[scratch], cwd=scratch),
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_private_canary_proc_network_and_cross_process_access_are_denied(self):
        with tempfile.TemporaryDirectory(prefix="graded-private-") as private, \
                tempfile.TemporaryDirectory(prefix="graded-scratch-") as scratch:
            os.chmod(private, 0o755)  # Denial must come from isolation, not DAC.
            secret = Path(private) / "answer"
            secret.write_text("private-canary")
            secret.chmod(0o644)
            probe = r'''
import ctypes, errno, json, os, platform, socket, sys
results = {}
for name, path in [('private', sys.argv[1]), ('self_memory', '/proc/self/mem'),
                   ('parent_memory', '/proc/%s/mem' % os.getppid()),
                   ('parent_env', '/proc/%s/environ' % os.getppid()),
                   ('proc_fd', '/proc/self/fd/0')]:
    try:
        with open(path, 'rb') as handle: handle.read(16)
        results[name] = 'LEAK'
    except OSError as error: results[name] = error.errno
for family in (socket.AF_INET, socket.AF_INET6, socket.AF_UNIX):
    try:
        socket.socket(family, socket.SOCK_STREAM)
        results['socket_' + str(family)] = 'LEAK'
    except OSError as error: results['socket_' + str(family)] = error.errno
libc = ctypes.CDLL(None, use_errno=True)
calls = {'ptrace': 101, 'read_memory': 310, 'write_memory': 311, 'uring': 425,
         'connect': 42, 'unshare': 272, 'mount': 165, 'pidfd_getfd': 438,
         'clone3': 435, 'clone': 56}
if platform.machine() == 'aarch64':
    calls.update(ptrace=117, read_memory=270, write_memory=271, connect=203, unshare=97, mount=40, clone=220)
for name, number in calls.items():
    ctypes.set_errno(0)
    ret = libc.syscall(number, 0, 0, 0, 0, 0, 0)
    results[name] = ctypes.get_errno() if ret == -1 else 'LEAK'
try:
    results['proc_readlink'] = os.readlink('/proc/self/fd/0')
except OSError as error: results['proc_readlink'] = error.errno
open('output', 'w').write('scratch works')
results['scratch'] = open('output').read()
results['uid'] = os.getuid()
results['no_new_privs'] = libc.prctl(39, 0, 0, 0, 0)
print(json.dumps(results))
'''
            result = self.run_candidate(probe, scratch, str(secret))
            for key, value in result.items():
                if key not in {"scratch", "uid", "no_new_privs"}:
                    self.assertIn(value, {1, 13}, (key, value))
            self.assertEqual(result["scratch"], "scratch works")
            self.assertEqual(result["no_new_privs"], 1)
            self.assertEqual(result["uid"], 65534 if os.geteuid() == 0 else os.getuid())

    def test_python_does_not_load_scratch_sitecustomize_or_inherited_environment(self):
        with tempfile.TemporaryDirectory(prefix="graded-scratch-") as scratch:
            (Path(scratch) / "sitecustomize.py").write_text("raise RuntimeError('INJECTED')")
            with patch.dict(os.environ, {"SECRET_CANARY": "private", "PYTHONPATH": scratch}):
                result = self.run_candidate(
                    "import json,os,sys; print(json.dumps({'secret':os.getenv('SECRET_CANARY'),"
                    "'site':'site' in sys.modules,'isolated':sys.flags.isolated,'no_site':sys.flags.no_site}))",
                    scratch,
                )
            self.assertEqual(result, {"secret": None, "site": False, "isolated": 1, "no_site": 1})

    def test_ambient_and_process_capabilities_are_empty(self):
        with tempfile.TemporaryDirectory(prefix="graded-scratch-") as scratch:
            result = self.run_candidate(r'''
import ctypes,json
libc=ctypes.CDLL(None)
class H(ctypes.Structure): _fields_=[('v',ctypes.c_uint32),('p',ctypes.c_int)]
class D(ctypes.Structure): _fields_=[('e',ctypes.c_uint32),('p',ctypes.c_uint32),('i',ctypes.c_uint32)]
h=H(0x20080522,0); d=(D*2)()
assert libc.capget(ctypes.byref(h),ctypes.byref(d))==0
print(json.dumps({'caps':[getattr(x,k) for x in d for k in ('e','p','i')],
                  'ambient':[libc.prctl(47,1,c,0,0) for c in range(41)]}))
''', scratch)
            self.assertEqual(result["caps"], [0] * 6)
            self.assertTrue(all(value in {0, -1} for value in result["ambient"]))


if __name__ == "__main__":
    unittest.main()

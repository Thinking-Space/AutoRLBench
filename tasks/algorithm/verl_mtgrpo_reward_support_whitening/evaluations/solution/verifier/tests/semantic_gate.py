"""Observe the two repair interfaces inside the mandatory Linux sandbox.

Only public inputs and candidate source cross stdin; reference answers stay in
this trusted parent. Kernel admission failures invalidate grading rather than
being interpreted as incorrect repairs. Resource and pipe limits also apply.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import random
import selectors
import subprocess
import sys
import tempfile
import time

import safe_io as s
import public_stdlib_runtime as public_python

MUTABLE_FILES = ("experiment/estimator.py", "experiment/policy_mask.py")
MAX_OUTPUT = 256 * 1024
ISOLATION_FAILURE = 90


class IsolationUnavailable(RuntimeError):
    """The trusted candidate isolation could not be established."""


def _sandbox():
    """Load only the verifier's pinned, standalone official runtime."""
    path = Path(__file__).with_name("graded_code.py")
    try:
        if path.is_symlink() or not path.is_file():
            raise IsolationUnavailable("trusted graded-code runtime is unavailable")
        spec = importlib.util.spec_from_file_location("mtgrpo_graded_code", path)
        if spec is None or spec.loader is None:
            raise IsolationUnavailable("trusted graded-code runtime cannot be loaded")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except IsolationUnavailable:
        raise
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise IsolationUnavailable("trusted graded-code runtime cannot be loaded") from error


def _admit(sandbox):
    try:
        if sys.platform != "linux" or sandbox.landlock_abi() < 3:
            raise IsolationUnavailable("Linux with Landlock ABI >= 3 is required")
    except IsolationUnavailable:
        raise
    except (AttributeError, OSError, RuntimeError, ValueError) as error:
        raise IsolationUnavailable("graded-code kernel admission failed") from error


WORKER = r'''
import contextlib, json, resource, sys, types
resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
resource.setrlimit(resource.RLIMIT_FSIZE, (256*1024, 256*1024))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
if sys.platform.startswith("linux"):
    resource.setrlimit(resource.RLIMIT_AS, (256*1024**2, 256*1024**2))
payload = json.load(sys.stdin)
modules = []
for name, source in zip(("candidate_estimator", "candidate_policy_mask"), payload["sources"]):
    module = types.ModuleType(name)
    module.__file__ = "<" + name + ">"
    with contextlib.redirect_stdout(sys.stderr):
        exec(compile(source, module.__file__, "exec"), module.__dict__)
    modules.append(module)
answers = []
for case in payload["cases"]:
    with contextlib.redirect_stdout(sys.stderr):
        estimate = modules[0].estimate(case["composed"], case["response_mask"], case["support"], epsilon=1e-8)
        policy = modules[1].select_policy_loss_mask(case["response_mask"], case["support"])
    answers.append({"estimate": estimate, "policy_mask": policy})
sys.stdout.write(json.dumps(answers, allow_nan=False, separators=(",", ":")))
'''


def reference(composed, response_mask, support):
    s.require(len(composed) == len(response_mask) == len(support), "challenge row mismatch")
    width = len(composed[0]) if composed else 0
    s.require(all(len(row) == width for matrix in (composed, response_mask, support) for row in matrix), "challenge rectangle mismatch")
    s.require(all(not yes or response_mask[i][j] for i, row in enumerate(support) for j, yes in enumerate(row)), "challenge support exceeds generation")
    selected = [value for i, row in enumerate(composed) for j, value in enumerate(row) if support[i][j]]
    count = len(selected)
    mean = math.fsum(selected) / count if count else 0.0
    variance = math.fsum((value - mean)**2 for value in selected) / (count - 1) if count > 1 else 0.0
    scale = math.sqrt(variance + 1e-8)
    return {"advantages": [[(value - mean) / scale if support[i][j] else 0.0 for j, value in enumerate(row)] for i, row in enumerate(composed)],
            "whitening_mask": support, "whitening_count": count,
            "whitening_mean": mean, "whitening_variance": variance}


def challenge_cases():
    cases = [
        {"composed": [[0., 2., 0., 0.], [-1., 0., 0., 0.]],
         "response_mask": [[True]*4, [True]*4],
         "support": [[True, True, False, False], [True, True, False, False]]},
        {"composed": [[0.]*5], "response_mask": [[True]*4+[False]], "support": [[True, False, True, False, False]]},
        {"composed": [[0., 3., 0.]], "response_mask": [[True]*3], "support": [[False, True, False]]},
        {"composed": [[0., 0., 0.]], "response_mask": [[True]*3], "support": [[False]*3]},
    ]
    rng = random.Random(192614)
    for _ in range(20):
        rows, width = rng.randrange(1, 5), rng.randrange(2, 10)
        response = [[rng.random() > .2 for _ in range(width)] for _ in range(rows)]
        support = [[yes and rng.random() > .45 for yes in row] for row in response]
        composed = [[rng.choice((0., -2., -.5, .25, 1., 3.)) if support[i][j] else 0. for j in range(width)] for i in range(rows)]
        cases.append({"composed": composed, "response_mask": response, "support": support})
    # Permutations and padding preserve eligibility and global sample moments.
    original = cases[0]
    perm = [3, 1, 0, 2]
    cases.append({key: [[row[j] for j in perm]+[False if key != "composed" else 0.] for row in reversed(matrix)] for key, matrix in original.items()})
    return cases


def check_answers(cases, answers):
    s.require(isinstance(answers, list) and len(answers) == len(cases), "semantic answer count mismatch")
    for index, (case, answer) in enumerate(zip(cases, answers)):
        expected = reference(**case)
        s.require(isinstance(answer, dict) and isinstance(answer.get("estimate"), dict), "semantic result must be an object")
        estimate = answer["estimate"]
        for key in ("whitening_mask",):
            s.require(estimate.get(key) == expected[key] and all(type(value) is bool for row in estimate[key] for value in row), f"semantic case {index}: {key} differs")
        s.require(answer.get("policy_mask") == case["support"] and all(type(value) is bool for row in answer["policy_mask"] for value in row), f"semantic case {index}: policy mask differs")
        s.require(s.integer(estimate.get("whitening_count")) and estimate["whitening_count"] == expected["whitening_count"], f"semantic case {index}: whitening count differs")
        for key in ("whitening_mean", "whitening_variance"):
            s.require(s.finite_number(estimate.get(key)) and math.isclose(estimate[key], expected[key], rel_tol=2e-6, abs_tol=2e-6), f"semantic case {index}: {key} differs")
        values = estimate.get("advantages")
        s.require(isinstance(values, list) and len(values) == len(expected["advantages"]), f"semantic case {index}: advantage row count")
        for i, (row, ref) in enumerate(zip(values, expected["advantages"])):
            s.require(isinstance(row, list) and len(row) == len(ref), f"semantic case {index}: advantage width")
            for j, (value, required) in enumerate(zip(row, ref)):
                s.require(s.finite_number(value) and math.isclose(value, required, rel_tol=2e-6, abs_tol=2e-6), f"semantic case {index}: advantage differs")
                s.require(case["support"][i][j] or value == 0., f"semantic case {index}: unsupported advantage nonzero")


def run_bounded(command, payload):
    """Exchange input and both outputs without filesystem-backed capture files."""
    deadline = time.monotonic() + 6
    process = None
    streams = {}
    buffers = {"stdout": bytearray(), "stderr": bytearray()}
    failure = None
    try:
        process = subprocess.Popen(**command, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        streams = {"stdin": process.stdin, "stdout": process.stdout, "stderr": process.stderr}
        position = 0
        with selectors.DefaultSelector() as selector:
            for name, stream in streams.items():
                os.set_blocking(stream.fileno(), False)
                selector.register(stream, selectors.EVENT_WRITE if name == "stdin" else selectors.EVENT_READ, name)
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    failure = "semantic candidate timed out"
                    break
                for key, _ in selector.select(min(.05, remaining)):
                    name, stream = key.data, key.fileobj
                    if name == "stdin":
                        try:
                            position += os.write(stream.fileno(), payload[position:position + 16384])
                        except BlockingIOError:
                            continue
                        except BrokenPipeError:
                            position = len(payload)
                        if position == len(payload):
                            selector.unregister(stream)
                            stream.close()
                    else:
                        try:
                            raw = os.read(stream.fileno(), 16384)
                        except BlockingIOError:
                            continue
                        if not raw:
                            selector.unregister(stream)
                            stream.close()
                            continue
                        available = MAX_OUTPUT - len(buffers[name])
                        buffers[name].extend(raw[:available])
                        if len(raw) > available:
                            failure = f"semantic candidate {name} exceeded limit"
                            break
                if failure is not None:
                    break
        if failure is None:
            try:
                process.wait(timeout=max(.001, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                failure = "semantic candidate timed out"
    except (OSError, ValueError) as error:
        raise IsolationUnavailable(
            f"semantic sandbox launch/pipe setup failed: {type(error).__name__}, errno={getattr(error, 'errno', None)}"
        ) from error
    finally:
        try:
            if process is not None and process.poll() is None:
                process.kill()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired as error:
                    raise IsolationUnavailable("semantic candidate could not be reaped after kill") from error
        finally:
            for stream in streams.values():
                if not stream.closed:
                    stream.close()
    code = process.returncode if process is not None else None
    stderr = bytes(buffers["stderr"])
    detail = f"returncode={code}, stderr={stderr[:2048]!r}"
    if code == ISOLATION_FAILURE:
        raise IsolationUnavailable(f"graded-code sandbox isolation could not be established ({detail})")
    if failure is not None:
        raise s.InvalidEvidence(f"{failure} ({detail})")
    s.require(code == 0, f"semantic candidate execution failed ({detail})")
    return bytes(buffers["stdout"])


def check(workspace: Path):
    sandbox = _sandbox()
    _admit(sandbox)
    sources = [s.raw_file(workspace, name).decode("utf-8") for name in MUTABLE_FILES]
    cases = challenge_cases()
    payload = json.dumps({"sources": sources, "cases": cases}, allow_nan=False).encode()
    s.require(len(payload) <= MAX_OUTPUT, "semantic source/input limit exceeded")
    # This is an independent verifier container's temporary communication
    # area. Results and all trusted inputs stay outside the allowed scratch.
    # The launcher changes scratch ownership to nobody when started as root;
    # the private random run parent must therefore permit traversal by that UID.
    runtime_base = Path("/tmp/autorlbench")
    try:
        created_base = False
        try:
            runtime_base.mkdir(mode=0o711)
            created_base = True
        except FileExistsError:
            pass
        if runtime_base.is_symlink() or not runtime_base.is_dir():
            raise IsolationUnavailable("semantic runtime base must be a real directory")
        if created_base:
            # chmod only our own new directory; mkdir's requested mode may
            # have been narrowed by the verifier's umask. Existing areas are
            # never repaired or relaxed by the task.
            runtime_base.chmod(0o711)
        if not runtime_base.stat().st_mode & 0o001:
            raise IsolationUnavailable("semantic runtime base is not traversable by the sandbox UID")
        with tempfile.TemporaryDirectory(prefix="semantic-", dir=runtime_base) as temporary:
            run_root = Path(temporary)
            run_root.chmod(0o711)
            scratch = run_root / "scratch"
            scratch.mkdir(mode=0o700)
            admission_work = run_root / "admission_work"
            admission_work.mkdir(mode=0o700)
            try:
                with public_python.public_runtime(run_root) as runtime:
                    admission = public_python.positive_admission(
                        runtime, sandbox, admission_work, run_bounded,
                    )
                    runtime.verify()
                    try:
                        command = runtime.command(sandbox, WORKER, scratch)
                    except (OSError, RuntimeError, ValueError) as error:
                        raise IsolationUnavailable("graded-code sandbox command setup failed") from error
                    try:
                        raw = run_bounded(command, payload)
                    finally:
                        runtime.verify()
                    runtime_summary = dict(runtime.summary, admission=admission,
                                           verified_after_candidate=True)
                    answers = s.json_bytes(raw)
            except public_python.RuntimeUnavailable as error:
                raise IsolationUnavailable(str(error)) from error
    except OSError as error:
        raise IsolationUnavailable(
            f"semantic temporary runtime setup/cleanup failed: errno={error.errno}"
        ) from error
    check_answers(cases, answers)
    return {"status": "passed", "cases": len(cases),
            "execution": "mandatory Linux graded-code sandbox; reference decisions in trusted parent",
            "public_runtime": runtime_summary}

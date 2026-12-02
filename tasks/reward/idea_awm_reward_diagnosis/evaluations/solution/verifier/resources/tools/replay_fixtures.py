"""Shared fixture materialization and verifier replay for the solution grader.

Self-contained on purpose: the verifier stage ships only
evaluations/solution/, so this module re-implements the small pieces of the
issue-level curation tools that the replay needs (sqlite fixture
materialization, rule loading, and a per-case timeout guard).
"""

from __future__ import annotations

import json
import importlib.util
import resource
import subprocess
import sys
import sqlite3
import tempfile
from pathlib import Path

CASE_TIMEOUT_S = 60


def materialize(path, tables):
    """Create a sqlite database at *path* from fixture {"table","ddl","rows"} dicts."""
    with sqlite3.connect(path) as conn:
        for table in tables:
            conn.execute(table["ddl"])
            if table["rows"]:
                placeholders = ",".join("?" for _ in table["rows"][0])
                conn.executemany(
                    'INSERT INTO "' + table["table"] + '" VALUES (' + placeholders + ")",
                    table["rows"],
                )


def load_rules(jsonl_path):
    """Yield (line_number, entry) for every parseable line of a verifier jsonl.

    Raises ValueError on the first malformed line: the training bridge loads
    this file wholesale, so any corruption is fatal regardless of which rule
    it touches.
    """
    rules = []
    with open(jsonl_path, "r", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"verifier file line {number} is not valid JSON: {exc}") from exc
            rules.append((number, entry))
    if not rules:
        raise ValueError("verifier file contains no entries")
    return rules


def find_rule(rules, scenario, task_idx):
    """Mirror awm.tools.find_scenario_entry: first (scenario, task_idx) match."""
    for _, entry in rules:
        if entry.get("scenario") != scenario:
            continue
        if entry.get("task_idx") != task_idx:
            continue
        return entry
    return None


class IsolationUnavailable(RuntimeError):
    """Infrastructure failure; never downgrade this to an ordinary wrong answer."""


def _sandbox():
    path = Path("/tests/graded_code.py")
    spec = importlib.util.spec_from_file_location("autorlbench_graded_code", path)
    if spec is None or spec.loader is None or not path.is_file():
        raise IsolationUnavailable("trusted graded-code sandbox is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MAX_OUTPUT_BYTES = 1 << 20


def _limits():
    resource.setrlimit(resource.RLIMIT_CPU, (CASE_TIMEOUT_S, CASE_TIMEOUT_S))
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_OUTPUT_BYTES, MAX_OUTPUT_BYTES))


def run_case(code, case):
    """Invoke with public episode inputs; retain all labels in this process.

    Every case gets a fresh opaque scratch directory, so neither its name nor
    previous cases expose class/expected decisions to candidate code.
    """
    sandbox = _sandbox()
    with tempfile.TemporaryDirectory(prefix="awm-observe-") as workdir:
        scratch = Path(workdir)
        materialize(scratch / "initial.db", case["initial_tables"])
        materialize(scratch / "final.db", case["final_tables"])
        (scratch / "candidate.py").write_text(code, encoding="utf-8")
        worker = scratch / "worker.py"
        worker.write_bytes(Path(__file__).with_name("observe_rule.py").read_bytes())
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            try:
                completed = subprocess.run(
                    **sandbox.sandbox_command([sys.executable, str(worker)], write_paths=[scratch], cwd=scratch),
                    input=json.dumps({"final_answer": case.get("final_answer")}).encode(),
                    stdout=stdout, stderr=stderr, timeout=CASE_TIMEOUT_S + 5, preexec_fn=_limits,
                )
            except subprocess.TimeoutExpired:
                return "error", "verifier timed out"
            if completed.returncode == 90:
                raise IsolationUnavailable("graded-code sandbox isolation could not be established")
            if completed.returncode != 0:
                return "error", "candidate rule worker failed"
            stdout.seek(0)
            data = stdout.read(MAX_OUTPUT_BYTES + 1)
            if len(data) > MAX_OUTPUT_BYTES:
                return "error", "candidate result exceeds output limit"
    try:
        result = json.loads(data)
    except (ValueError, UnicodeError):
        return "error", "candidate did not return a JSON observation"
    # Completion is the candidate function's actual interface. A claimed
    # score/passed/correct field never constitutes an observed completion.
    if not isinstance(result, dict) or not isinstance(result.get("result"), str):
        return "error", "candidate must return a string result"
    return ("complete" if result["result"] == "complete" else "incomplete"), json.dumps(result, sort_keys=True)


def replay_all(get_code, cases):
    """Compare isolated raw completion values against private expected labels."""
    results, errors, sources = {}, [], {}
    for case in cases:
        rule = case["rule"]
        expected = "complete" if case["expect"] == "accept" else "incomplete"
        key = (rule["scenario"], rule["task_idx"])
        try:
            if key not in sources:
                # source_name may itself reveal an author-side task identifier;
                # it is diagnostic metadata and is never delivered to workers.
                code, _source_name = get_code(*key)
                if not isinstance(code, str) or len(code.encode()) > 1 << 20:
                    raise ValueError("missing or oversized candidate code")
                sources[key] = code
            verdict, detail = run_case(sources[key], case)
        except IsolationUnavailable:
            raise
        except Exception as exc:
            verdict, detail = "error", f"rule replay failed: {type(exc).__name__}: {exc}"
        if verdict == "error":
            errors.append(f"{case['case_id']}: {detail}")
        results[case["case_id"]] = {
            "verdict": verdict, "expected": expected,
            "correct": verdict == expected, "detail": detail,
        }
    return results, errors

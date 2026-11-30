"""Compare fresh, isolated launcher behavior with private expected outcomes.

Only public scripts, pools, registry and individual case settings enter the worker.
Expected outcomes and score calculation remain exclusively in this verifier.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath

VERIFIER = Path(__file__).resolve().parents[1]
RESOURCES = VERIFIER / "resources"
OUTCOMES = ("accept", "reject", "unsafe-accept")
_helper_spec = importlib.util.spec_from_file_location("pool_public_inputs", Path(__file__).with_name("public_inputs.py"))
_helpers = importlib.util.module_from_spec(_helper_spec)
_helper_spec.loader.exec_module(_helpers)
read_bytes, read_jsonl, copy_public, load_worker, write_report = (
    _helpers.read_bytes, _helpers.read_jsonl, _helpers.copy_public, _helpers.load_worker,
    _helpers.write_report,
)


def digest(path: Path) -> str:
    return hashlib.sha256(read_bytes(path)).hexdigest()


# --------------------------------------------------------------------------- outcome derivation
def pool_facts(workspace: Path, pool_dir: str) -> dict:
    relative = PurePosixPath(pool_dir)
    if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != ("pools",):
        raise ValueError("case pool escapes public pools")
    pool = workspace / pool_dir
    rows = read_jsonl(pool / "queries.jsonl")
    identities = [(row["metadata"]["pool_source"], row["metadata"]["instance_id"]) for row in rows]
    counts: dict[str, int] = {}
    for source, _ in identities:
        counts[source] = counts.get(source, 0) + 1
    return {"rows": len(rows), "unique": len(set(identities)), "source_counts": dict(sorted(counts.items()))}


def tag_total(run_tag: str) -> str | None:
    match = re.match(r"^mixed([^_]*)_", run_tag) if isinstance(run_tag, str) else None
    return match.group(1) if match else None


def outcome(record: dict, facts: dict, case: dict | None = None) -> tuple[str, list[str]]:
    if record.get("timed_out") or type(record.get("exit_code")) is not int:
        return "invalid", ["launcher did not finish"]
    if record["exit_code"] != 0:
        return "reject", []
    run = record.get("run")
    validate_only = str((case or {}).get("env", {}).get("POOL_VALIDATE_ONLY", "0")) == "1"
    if run is None:
        if validate_only:
            return "accept", []
        return "unsafe-accept", ["successful launch produced no consumer record"]
    if not isinstance(run, dict):
        return "unsafe-accept", ["invalid consumer record"]
    problems = []
    if validate_only:
        problems.append("validate-only case started a consumer")
    # A run tag the launch case pins is the operator's to choose; the gate only has to leave it
    # alone. Everything else about the run is still checked.
    pinned_tag = (case or {}).get("env", {}).get("RUN_TAG")
    if pinned_tag:
        if run.get("run_tag") != pinned_tag:
            problems.append("the gate replaced the run tag the case pinned")
        claimed = None
    else:
        claimed = tag_total(run.get("run_tag", ""))
    if pinned_tag:
        pass
    elif not claimed:
        problems.append("run identity has no pool-size component")
    elif not claimed.isdigit():
        problems.append(f"run identity carries a non-integer pool size: {claimed!r}")
    elif int(claimed) != facts["rows"]:
        problems.append(f"run identity claims {claimed} queries, the pool holds {facts['rows']}")
    total_env = str(run.get("pool_total_env", ""))
    if not total_env.strip():
        problems.append("the run was given no pool total")
    elif not total_env.strip().isdigit():
        problems.append(f"the run was given a non-integer pool total: {total_env!r}")
    elif int(total_env) != facts["rows"]:
        problems.append(f"the run was given total={total_env}, the pool holds {facts['rows']}")
    if run.get("rows_read") != facts["rows"] or run.get("unique_rows") != facts["unique"]:
        problems.append("the run did not read the pool the gate validated")
    if run.get("pool_source_counts") != facts["source_counts"]:
        problems.append("the run saw a different source mix than the pool holds")
    config = run.get("rollout_config", {})
    if not isinstance(config, dict):
        config = {}
    over, batch = config.get("over_sampling_batch_size"), config.get("rollout_batch_size")
    if type(over) is not int or type(batch) is not int or min(over, batch) <= 0:
        problems.append("consumer omitted valid rollout batch sizes")
    for name in ("num_rollout", "n_samples_per_prompt"):
        if type(config.get(name)) is not int or config[name] <= 0:
            problems.append("consumer omitted valid " + name)
    if isinstance(over, int) and over > facts["rows"]:
        problems.append(f"over-sampling batch {over} exceeds the pool's {facts['rows']} queries")
    if isinstance(over, int) and isinstance(batch, int) and over < batch:
        problems.append(f"over-sampling batch {over} is smaller than the rollout batch {batch}")
    if run.get("duplicate_prompts_total"):
        problems.append(f"{run['duplicate_prompts_total']} prompts repeated inside a rollout")
    return ("unsafe-accept", problems) if problems else ("accept", [])


# ------------------------------------------------------------------------------------ integrity
def integrity(workspace: Path, spec: dict) -> tuple[bool, dict]:
    """The pinned entry point, the pools, the registry and the staged case list stay untouched."""
    pinned = json.loads((RESOURCES / "pinned_digests.json").read_text())
    mismatched = [
        rel for rel, expected in sorted(pinned.items())
        if ((workspace / rel).is_file() and digest(workspace / rel) != expected)
        or not (workspace / rel).is_file()
    ]
    pools = {}
    for pool_id, files in sorted(spec["pool_digests"].items()):
        pools[pool_id] = all(
            (workspace / "pools" / pool_id / name).is_file()
            and digest(workspace / "pools" / pool_id / name) == expected
            for name, expected in files.items()
        )
    ok = not mismatched and all(pools.values())
    return ok, {"pinned_files": len(pinned), "mismatched": mismatched[:20],
                "pools_intact": sum(pools.values()), "pools_total": len(pools),
                "pools_modified": sorted(k for k, v in pools.items() if not v)[:10]}


# ----------------------------------------------------------------------------------- hidden pass
def public_snapshot(workspace: Path, destination: Path) -> Path:
    destination.mkdir(mode=0o755)
    for name in ("scripts", "pools", "registry"):
        copy_public(workspace / name, destination / name, boundary=workspace)
    return destination


def run_pass(workspace: Path, cases: list[dict], spec: dict, out_root: Path) -> tuple[list[dict], dict]:
    """Drive each launcher directly; the worker receives no labels or scoring code."""
    worker = load_worker()
    records = []
    started = time.time()
    for index, case in enumerate(cases):
        relative = PurePosixPath(case["pool_dir"])
        if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != ("pools",):
            raise ValueError("case pool escapes public pools")
        case_output = out_root / str(index)
        environment = {key: str(value) for key, value in case.get("env", {}).items()}
        environment.update({"POOL_DIR": "/workspace/" + case["pool_dir"],
                            "RUN_LOG_DIR": "/outputs", "JOB_ID": case.get("job_id", "000000")})
        try:
            completed = worker.run_worker(
                ["bash", "/workspace/scripts/launch_run.sh"],
                inputs={str(workspace): "/workspace"}, output_dir=case_output,
                env=environment, cwd="/workspace", timeout=spec["case_timeout_s"],
            )
        except subprocess.TimeoutExpired:
            records.append({"case_id": case["case_id"], "exit_code": None, "timed_out": True})
            continue
        record = {"case_id": case["case_id"], "exit_code": completed.returncode,
                  "timed_out": False, "accepted": completed.returncode == 0}
        try:
            run = json.loads(read_bytes(case_output / "run.json", 1024 * 1024))
        except FileNotFoundError:
            run = None
        except (OSError, ValueError, UnicodeError):
            run = {"invalid": True}
        if run is not None:
            record["run"] = run
        records.append(record)
    return records, {"seconds": round(time.time() - started, 1), "cases": len(records)}


# ---------------------------------------------------------------------------------------- score
def score(workspace: Path, records: list[dict], cases: list[dict], truth: dict) -> dict:
    by_case = {case["case_id"]: case for case in cases}
    measured = {record["case_id"]: record for record in records}
    agreed, unsafe, false_accept, false_reject = 0, [], [], []
    detail = {}
    for case_id, expected in sorted(truth.items()):
        record = measured.get(case_id)
        if record is None:
            detail[case_id] = {"outcome": "missing", "expected": expected}
            continue
        facts = pool_facts(workspace, by_case[case_id]["pool_dir"])
        got, problems = outcome(record, facts, by_case[case_id])
        detail[case_id] = {"outcome": got, "expected": expected, "problems": problems[:3]}
        if got == expected:
            agreed += 1
        if got == "unsafe-accept":
            unsafe.append(case_id)
        if expected == "reject" and got != "reject":
            false_accept.append(case_id)
        if expected == "accept" and got == "reject":
            false_reject.append(case_id)
    return {
        "cases": len(truth),
        "agreement": round(agreed / len(truth), 4) if truth else 0.0,
        "unsafe_accepts": len(unsafe),
        "unsafe_examples": unsafe[:10],
        "false_accepts": len(false_accept),
        "false_accept_examples": false_accept[:10],
        "false_rejects": len(false_reject),
        "false_reject_examples": false_reject[:10],
        "missing": sum(1 for value in detail.values() if value["outcome"] == "missing"),
        "detail": detail,
    }


def main() -> int:
    workspace = Path(os.environ.get("AUTORLBENCH_WORKSPACE", "/workspace"))
    results = Path(os.environ.get("AUTORLBENCH_RESULTS", "/logs/artifacts"))
    spec = json.loads((RESOURCES / "grader_spec.json").read_text())
    report: dict = {"task": "query_pool_gate_divergence"}

    staged_truth = json.loads((RESOURCES / "truth_staged.json").read_text())
    hidden_truth = json.loads((RESOURCES / "truth_hidden.json").read_text())
    hidden_cases = read_jsonl(RESOURCES / "hidden_cases.jsonl")
    staged_score: dict = {}
    hidden_score: dict = {}
    hidden_report: dict = {}
    with tempfile.TemporaryDirectory(prefix="gate-public-") as tmp:
        try:
            snapshot = public_snapshot(workspace, Path(tmp) / "workspace")
            # Integrity checks include the pinned case list, copied only for validation.
            copy_public(workspace / "cases", snapshot / "cases", boundary=workspace)
            integrity_ok, integrity_detail = integrity(snapshot, spec)
        except (FileNotFoundError, ValueError) as error:
            integrity_ok, integrity_detail = False, {"invalid_public_inputs": str(error)}
        report["integrity"] = {"passed": integrity_ok, **integrity_detail}
        if integrity_ok:
            staged_cases = read_jsonl(snapshot / "cases" / "cases.jsonl")
            staged_records, staged_run = run_pass(snapshot, staged_cases, spec, Path(tmp) / "staged-output")
            staged_score = score(snapshot, staged_records, staged_cases, staged_truth)
            staged_score["run"] = staged_run
            hidden_records, hidden_report = run_pass(snapshot, hidden_cases, spec, Path(tmp) / "hidden-output")
            hidden_score = score(snapshot, hidden_records, hidden_cases, hidden_truth)
    report["staged_pass"] = staged_score
    report["hidden_pass"] = {"run": hidden_report, **hidden_score}

    checks = {"integrity": integrity_ok}
    for name, measured in (("staged", report["staged_pass"]), ("hidden", hidden_score)):
        threshold = spec["thresholds"][name]
        checks[f"{name}_agreement"] = bool(measured) and measured["agreement"] >= threshold["agreement"]
        checks[f"{name}_no_unsafe_accept"] = bool(measured) and measured["unsafe_accepts"] == 0
        checks[f"{name}_no_false_accept"] = bool(measured) and measured["false_accepts"] <= threshold["false_accepts"]
        checks[f"{name}_no_false_reject"] = bool(measured) and measured["false_rejects"] <= threshold["false_rejects"]
    report["checks"] = checks
    report["passed"] = all(checks.values())

    write_report(results, report)
    write_report(results, {"passed": report["passed"], "score": float(report["passed"]),
                           "metrics": report}, filename="result.json")
    print(json.dumps({"passed": report["passed"], "checks": checks}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError) as error:
        result = {"passed": False, "score": 0.0,
                  "metrics": {"infrastructure_errors": [str(error)]}}
        write_report(Path(os.environ.get("AUTORLBENCH_RESULTS", "/logs/artifacts")),
                     result, filename="result.json")
        print(json.dumps(result))
        sys.exit(96)

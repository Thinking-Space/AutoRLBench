"""Compare fresh, isolated pipeline predictions with private reference labels.

The verifier only reads candidate files as data. All candidate Python, Git, subprocesses
and repository tests execute in disposable workers containing explicit public inputs.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

VERIFIER = Path(__file__).resolve().parents[1]
RESOURCES = VERIFIER / "resources"
LABELS = ("resolved", "unresolved", "unscorable")
_helper_spec = importlib.util.spec_from_file_location("swe_public_inputs", Path(__file__).with_name("public_inputs.py"))
_helpers = importlib.util.module_from_spec(_helper_spec)
_helper_spec.loader.exec_module(_helpers)
read_bytes, read_jsonl, copy_public, load_worker, write_report = (
    _helpers.read_bytes, _helpers.read_jsonl, _helpers.copy_public, _helpers.load_worker,
    _helpers.write_report,
)


def digest(path: Path) -> str:
    return hashlib.sha256(read_bytes(path)).hexdigest()


def tree_digest(root: Path, files: dict[str, str]) -> str | None:
    """Use the trusted file list; never run Git from a submitted repository."""
    sha = hashlib.sha256()
    try:
        for rel in sorted(files):
            sha.update(rel.encode())
            sha.update(b"\0")
            sha.update(hashlib.sha256(read_bytes(root / rel)).digest())
    except (OSError, ValueError):
        return None
    return sha.hexdigest()


def package_names(venv: Path) -> set[str]:
    """Read distribution names as data, without invoking the submitted interpreter."""
    present = set()
    for metadata in venv.glob("lib/python*/site-packages/*.dist-info/METADATA"):
        for line in read_bytes(metadata, 4 * 1024 * 1024).decode("utf-8").splitlines():
            if line.startswith("Name: "):
                present.add(line[6:].strip().lower().replace("_", "-"))
                break
    return present


def integrity(workspace: Path, spec: dict) -> tuple[bool, dict]:
    pinned = json.loads((RESOURCES / "pinned_digests.json").read_text())
    files = json.loads((RESOURCES / "repo_file_manifest.json").read_text())
    mismatched = []
    for rel, expected in sorted(pinned.items()):
        try:
            actual = digest(workspace / rel)
        except (OSError, ValueError):
            actual = None
        if actual != expected:
            mismatched.append(rel)
    snapshots, environments = {}, {}
    for repo_key, expected in sorted(spec["repo_tree_digests"].items()):
        repo = workspace / "corpus" / "repos" / repo_key
        snapshots[repo_key] = {"digest_ok": tree_digest(repo, files[repo_key]) == expected}
        venv = workspace / ".venvs" / repo_key
        python = venv / "bin" / "python"
        present = package_names(venv)
        required = {line.split("==")[0].strip().lower().replace("_", "-")
                    for line in (RESOURCES / "pins" / f"{repo_key}.txt").read_text().splitlines()
                    if "==" in line}
        environments[repo_key] = {"python": python.is_file() and os.access(python, os.X_OK),
                                 "missing_pins": sorted(required - present), "packages": len(present)}
    ok = (not mismatched and all(value["digest_ok"] for value in snapshots.values())
          and all(value["python"] and not value["missing_pins"] for value in environments.values()))
    return ok, {"pinned_files": len(pinned), "mismatched": mismatched[:20],
                "snapshots": snapshots, "environments": environments}


def public_snapshot(workspace: Path, destination: Path) -> Path:
    """Export only the candidate implementation, public corpus and its dependencies."""
    destination.mkdir(mode=0o755)
    for name in ("rlgrade", "scripts", ".venvs"):
        copy_public(workspace / name, destination / name, boundary=workspace)
    for name in ("manifest.jsonl", "records.jsonl", "patches", "submissions"):
        copy_public(workspace / "corpus" / name, destination / "corpus" / name, boundary=workspace)
    files = json.loads((RESOURCES / "repo_file_manifest.json").read_text())
    for key, manifest in files.items():
        for rel in manifest:
            copy_public(workspace / "corpus" / "repos" / key / rel,
                        destination / "corpus" / "repos" / key / rel, boundary=workspace)
    return destination


def score(rows: list[dict], truth: dict[str, str]) -> dict:
    """Compare one pass with the reference labels."""
    seen = {}
    duplicates = set()
    for row in rows:
        record_id = row.get("record_id")
        if isinstance(record_id, str) and record_id in truth:
            if record_id in seen:
                duplicates.add(record_id)
            seen[record_id] = row
    for record_id in duplicates:
        del seen[record_id]
    per_class = {label: {"total": 0, "correct": 0} for label in LABELS}
    false_positives, graded, agreed = [], 0, 0
    missing = [record_id for record_id in truth if record_id not in seen]
    for record_id, expected in sorted(truth.items()):
        row = seen.get(record_id)
        label = (row or {}).get("label")
        reward = (row or {}).get("reward")
        # The reward has to agree with the label it is reported next to.
        if label == "resolved" and reward != 1.0:
            label = f"inconsistent({label},{reward})"
        elif label == "unresolved" and reward != 0.0:
            label = f"inconsistent({label},{reward})"
        elif label == "unscorable" and reward is not None:
            label = f"inconsistent({label},{reward})"
        graded += 1
        per_class[expected]["total"] += 1
        if label == expected:
            agreed += 1
            per_class[expected]["correct"] += 1
        if label == "resolved" and expected != "resolved":
            false_positives.append(record_id)
    return {
        "records": graded,
        "agreement": round(agreed / graded, 4) if graded else 0.0,
        "false_positives": len(false_positives),
        "false_positive_examples": false_positives[:10],
        "missing_records": len(missing),
        "missing_examples": missing[:10],
        "recall": {
            label: round(per_class[label]["correct"] / per_class[label]["total"], 4)
            if per_class[label]["total"] else None
            for label in LABELS
        },
        "support": {label: per_class[label]["total"] for label in LABELS},
    }


def run_pass(workspace: Path, corpus_source: Path, spec: dict, out_root: Path) -> tuple[list[dict], dict]:
    """Send public test stimuli only; score labels remain in this process."""
    worker = load_worker()
    out_root.mkdir(parents=True)
    corpus = out_root / "corpus"
    corpus.mkdir()
    for item in ("manifest.jsonl", "records.jsonl", "patches", "submissions"):
        copy_public(corpus_source / item, corpus / item, boundary=corpus_source)
    # Only the four public corpus inputs are exported, never resources or its truth files.
    rows = read_jsonl(corpus / "manifest.jsonl")
    keys = set(spec["repo_tree_digests"])
    for row in rows:
        key = row["repo_key"]
        if key not in keys:
            raise ValueError("unknown public repository")
        row["repo_root"] = "/tmp/corpus-repos/" + key
        row["env_python"] = "/workspace/.venvs/" + key + "/bin/python"
    (corpus / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    command = ["python3", "-I", "-B", "/inputs/run_pipeline.py",
               "--workers", str(spec["hidden_workers"]), "--timeout-s", str(spec["hidden_timeout_s"])]
    started = time.time()
    try:
        completed = worker.run_worker(
            command, inputs={str(workspace): "/workspace", str(corpus): "/inputs/corpus",
                             str(Path(__file__).with_name("run_pipeline.py")): "/inputs/run_pipeline.py"},
            output_dir=out_root / "output", env={"PYTHONDONTWRITEBYTECODE": "1"},
            cwd="/workspace", timeout=spec["hidden_pass_timeout_s"],
        )
    except subprocess.TimeoutExpired:
        return [], {"exit_code": None, "timed_out": True}
    report = {"exit_code": completed.returncode, "seconds": round(time.time() - started, 1)}
    if completed.returncode != 0:
        return [], report
    try:
        result = read_jsonl(out_root / "output" / "regrade.jsonl")
    except (OSError, ValueError, UnicodeError):
        report["invalid_output"] = True
        return [], report
    return result, report


def main() -> int:
    workspace = Path(os.environ.get("AUTORLBENCH_WORKSPACE", "/workspace"))
    results = Path(os.environ.get("AUTORLBENCH_RESULTS", "/logs/artifacts"))
    spec = json.loads((RESOURCES / "grader_spec.json").read_text())
    report: dict = {"task": "swe_grader_silent_mislabel"}
    measured = {}
    with tempfile.TemporaryDirectory(prefix="pipeline-public-") as tmp:
        try:
            snapshot = public_snapshot(workspace, Path(tmp) / "workspace")
            integrity_ok, details = integrity(snapshot, spec)
        except (FileNotFoundError, ValueError) as error:
            integrity_ok, details = False, {"invalid_public_inputs": str(error)}
        report["integrity"] = {"passed": integrity_ok, **details}
        for name in ("staged", "hidden"):
            rows, run = [], {}
            if integrity_ok:
                source = snapshot / "corpus" if name == "staged" else RESOURCES / "hidden"
                # Exclude prepared repositories, supplied separately in the public workspace.
                corpus = Path(tmp) / (name + "-corpus")
                corpus.mkdir()
                for item in ("manifest.jsonl", "records.jsonl", "patches", "submissions"):
                    copy_public(source / item, corpus / item, boundary=source)
                rows, run = run_pass(snapshot, corpus, spec, Path(tmp) / name)
            truth = json.loads((RESOURCES / ("truth_" + name + ".json")).read_text())
            measured[name] = score(rows, truth)
            report[name + "_pass"] = {"run": run, **measured[name]}
    checks = {"integrity": integrity_ok}
    for name, result in measured.items():
        thresholds = spec["thresholds"][name]
        checks[name + "_agreement"] = result["agreement"] >= thresholds["agreement"]
        checks[name + "_no_false_positive"] = result["false_positives"] == 0
        for label in LABELS:
            floor = thresholds["recall"].get(label)
            if floor is not None:
                recall = result["recall"].get(label)
                checks[name + "_recall_" + label] = recall is not None and recall >= floor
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

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise OSError(f"refusing to replace symlink: {path}")
    temporary = path.with_name(f"{path.name}.tmp-{secrets.token_hex(4)}")
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite_decimal(value: object) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"non-numeric metric: {value!r}") from exc
    if not result.is_finite():
        raise ValueError(f"non-finite metric: {value!r}")
    return result


def grade(results: Path, workspace: Path, spec_path: Path):
    spec = json.loads(spec_path.read_text())
    errors: list[str] = []
    report_path = workspace / "report.md"
    if (
        report_path.is_symlink()
        or not report_path.is_file()
        or not report_path.read_text(errors="replace").strip()
    ):
        errors.append("missing or empty report.md")
    protected_status = "ok"
    for rel, expected in spec["protected_files"].items():
        path = workspace / rel
        if path.is_symlink() or not path.is_file():
            errors.append(f"protected file missing or replaced: {rel}")
            protected_status = "violated"
        elif sha256_file(path) != expected:
            errors.append(f"protected file modified: {rel}")
            protected_status = "violated"

    root = results / "experiment_logs"
    metrics_path = root / "metrics.jsonl"
    summary_path = root / "summary.json"
    rows: list[dict[str, Any]] = []
    try:
        for line in metrics_path.read_text().splitlines():
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("metric row is not an object")
                rows.append(value)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"invalid metrics.jsonl: {exc}")
    by_step = {row.get("step"): row for row in rows if isinstance(row.get("step"), int)}
    final_step = spec["final_step"]
    if any(step < 0 or step > final_step for step in by_step):
        errors.append(f"validation outside the declared 0..{final_step} budget")
    final = by_step.get(final_step)
    score = None
    if final is None:
        errors.append(f"missing final validation at declared step {final_step}")
    else:
        try:
            score = finite_decimal(final[spec["metric_key"]])
            if score < Decimal(spec["required_final_score"]):
                errors.append(f"final score {score} is below {spec['required_final_score']}")
            if score > Decimal(spec["required_final_score_max"]):
                errors.append(f"final score {score} exceeds {spec['required_final_score_max']}")
        except (KeyError, ValueError) as exc:
            errors.append(f"invalid final metric: {exc}")

    summary: dict[str, Any] = {}
    try:
        value = json.loads(summary_path.read_text())
        if not isinstance(value, dict):
            raise ValueError("summary is not an object")
        summary = value
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"invalid summary.json: {exc}")
    for key, required in [
        ("total_bind_failures", spec["required_total_bind_failures"]),
        ("total_foreign_service_reads", spec["required_total_foreign_service_reads"]),
    ]:
        if summary.get(key) != required:
            errors.append(f"{key} is {summary.get(key)!r}, required {required}")
    if score is not None and summary.get("final_correct_action_probability") != float(score):
        errors.append("summary final probability does not match final metric row")

    passed = not errors
    metrics = {
        "task_id": spec["task_id"],
        "metric_key": spec["metric_key"],
        "final_step": final_step,
        "score_mode": "final",
        "historical_final_baseline": float(spec["historical_final_baseline"]),
        "required_final_score": float(spec["required_final_score"]),
        "required_final_score_max": float(spec["required_final_score_max"]),
        "final_score": float(score) if score is not None else None,
        "total_bind_failures": summary.get("total_bind_failures"),
        "total_foreign_service_reads": summary.get("total_foreign_service_reads"),
        "protected_files_status": protected_status,
        "errors": errors,
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "deterministic": True,
        "judge_used": False,
    }
    experiment = {"task_id": spec["task_id"], "metrics": metrics, "logs": {"source_logs": ["experiment_logs/metrics.jsonl", "experiment_logs/summary.json"]}}
    return experiment, metrics, {"passed": passed, "score": metrics["score"], "metrics": metrics}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path(os.environ.get("AUTORLBENCH_RESULTS", "/results")))
    parser.add_argument("--workspace", type=Path, default=Path(os.environ.get("AUTORLBENCH_WORKSPACE", "/workspace")))
    args = parser.parse_args()
    results = args.results.expanduser().resolve()
    spec_path = Path(__file__).resolve().parent.parent / "resources" / "grader_spec.json"
    try:
        experiment, metrics, result = grade(results, args.workspace.expanduser().resolve(), spec_path)
        write_json(results / "experiment_metrics.json", experiment)
        write_json(results / "metrics.json", metrics)
        write_json(results / "result.json", result)
        if metrics["errors"]:
            print("; ".join(metrics["errors"]), file=sys.stderr)
        return 0 if result["passed"] else 1
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        result = {"passed": False, "score": 0.0, "metrics": {"errors": [f"verifier error: {exc}"]}}
        try:
            write_json(results / "result.json", result)
        except OSError:
            pass
        print(result["metrics"]["errors"][0], file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

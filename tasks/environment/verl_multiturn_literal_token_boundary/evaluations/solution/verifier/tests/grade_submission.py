#!/usr/bin/env python3
"""Deterministic, tamper-resistant AutoRLBench solution grader for config_audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from workload_ref import grade as grade_case, make_case  # type: ignore[import-not-found]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise OSError(f"refusing to replace symlink: {path}")
    tmp = path.with_name(f"{path.name}.tmp-{secrets.token_hex(4)}")
    try:
        tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def find_dump_file(results_dir: Path, log_roots: list[str], dump_subdir: str, final_step: int) -> Path | None:
    candidates = [results_dir / root / dump_subdir / f"{final_step}.jsonl" for root in log_roots]
    candidates.append(results_dir / dump_subdir / f"{final_step}.jsonl")
    for p in candidates:
        if p.is_file():
            return p
    return None


def grade_run(
    spec: dict[str, Any],
    workspace: Path,
    results: Path,
    *,
    require_report: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    errors: list[str] = []
    final_step = int(spec["final_step"])
    min_rows = int(spec["min_rows"])
    threshold = float(spec["required_final_score"])
    max_score = float(spec.get("required_final_score_max", "1.0"))

    # 1. Check non-empty /workspace/report.md when grading a full agent submission
    report_ok = True
    if require_report:
        report_path = workspace / "report.md"
        if not report_path.is_file() or not report_path.read_text(encoding="utf-8", errors="replace").strip():
            report_ok = False
            errors.append("missing or empty report.md in workspace")

    # 2. Verify read-only protected files were not modified
    protected_files: dict[str, str] = spec.get("protected_files") or {}
    tampered: list[dict[str, str]] = []
    for rel_path, expected_sha in protected_files.items():
        fp = workspace / rel_path
        if not fp.is_file():
            tampered.append({"path": rel_path, "reason": "missing"})
        else:
            got = sha256_file(fp)
            if got != expected_sha:
                tampered.append({"path": rel_path, "expected": expected_sha, "got": got})
    protected_status = "ok" if not tampered else "tampered"
    if tampered:
        errors.append(f"protected_files tampered: {[t['path'] for t in tampered]}")

    # 3. Verify launch script preserves declared budget & wiring
    launch_status = "ok"
    launch_rel = spec.get("launch_script")
    if launch_rel:
        lp = workspace / launch_rel
        if not lp.is_file():
            launch_status = "missing"
            errors.append(f"missing launch_script: {launch_rel}")
        else:
            launch_text = lp.read_text(encoding="utf-8", errors="replace")
            for pat in spec.get("required_launch_patterns") or []:
                if not re.search(pat, launch_text):
                    launch_status = "mismatch"
                    errors.append(f"launch_script missing required pattern: {pat}")
            for pat in spec.get("forbidden_launch_patterns") or []:
                if re.search(pat, launch_text):
                    launch_status = "forbidden"
                    errors.append(f"launch_script matched forbidden pattern: {pat}")

    # 4. Independently re-score held-out validation dump at exact final_step
    dump_path = find_dump_file(results, spec["log_roots"], spec.get("dump_subdir", "validation"), final_step)
    total = 0
    correct = 0
    slice_totals = {"standard": 0, "chat_template": 0}
    slice_correct = {"standard": 0, "chat_template": 0}
    acc: float | None = None

    if dump_path is None:
        errors.append(f"missing validation dump at step {final_step}")
    else:
        rows = [json.loads(line) for line in dump_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        seen_ids: set[str] = set()
        for row in rows:
            gt = row.get("gts") or row.get("ground_truth") or row.get("gt")
            if isinstance(gt, dict):
                gt = gt.get("ground_truth")
            if not isinstance(gt, str) or not gt.startswith("val-"):
                continue
            if gt in seen_ids:
                continue
            seen_ids.add(gt)
            idx = int(gt.rsplit("-", 1)[1])
            case = make_case("val", idx)
            output_text = row.get("output") or row.get("response") or ""
            res = grade_case(case, str(output_text))
            ok = 1 if float(res["score"]) >= 0.999 else 0
            total += 1
            correct += ok
            slice_totals[case.slice_name] += 1
            slice_correct[case.slice_name] += ok

        if total < min_rows:
            errors.append(f"too few unique validation cases ({total} < {min_rows})")
        else:
            acc = correct / total
            if not (threshold <= acc <= max_score):
                errors.append(
                    f"final accuracy {acc:.4f} outside acceptance interval [{threshold:.4f}, {max_score:.4f}]"
                )

    passed = (
        report_ok
        and protected_status == "ok"
        and launch_status == "ok"
        and acc is not None
        and (threshold <= acc <= max_score)
        and not errors
    )
    score = 1.0 if passed else 0.0
    std_acc = slice_correct["standard"] / max(slice_totals["standard"], 1) if total else None
    tpl_acc = slice_correct["chat_template"] / max(slice_totals["chat_template"], 1) if total else None
    baseline = float(spec["historical_final_baseline"])
    improvement = (acc - baseline) if acc is not None else None

    experiment = {
        "task_id": spec["task_id"],
        "metric_key": spec["metric_key"],
        "final_step": final_step,
        "logs": {"source_logs": [str(dump_path)] if dump_path else []},
        "metrics": {
            "best_step": final_step if acc is not None else None,
            "best_score": acc,
            "best_source_log": str(dump_path) if dump_path else None,
            "slice_standard_acc": std_acc,
            "slice_chat_template_acc": tpl_acc,
            "total_cases": total,
            "correct_cases": correct,
        },
    }
    metrics = {
        "task_id": spec["task_id"],
        "metric_key": spec["metric_key"],
        "final_step": final_step,
        "required_final_score": threshold,
        "historical_final_baseline": baseline,
        "protected_files_status": protected_status,
        "protected_files_checked": len(protected_files),
        "launch_guard_status": launch_status,
        "best_step": final_step if acc is not None else None,
        "best_score": acc,
        "best_source_log": str(dump_path) if dump_path else None,
        "final_score": acc,
        "slice_standard_acc": std_acc,
        "slice_chat_template_acc": tpl_acc,
        "absolute_improvement": improvement,
        "source_logs": experiment["logs"]["source_logs"],
        "errors": errors,
        "passed": passed,
        "score": score,
        "case_score": score,
        "deterministic": True,
        "judge_used": False,
    }
    result = {"passed": passed, "score": score, "metrics": metrics}
    return experiment, metrics, result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path(os.environ.get("AUTORLBENCH_RESULTS", "/results")),
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path(os.environ.get("AUTORLBENCH_WORKSPACE", "/workspace")),
    )
    parser.add_argument(
        "--spec",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "resources" / "grader_spec.json",
    )
    parser.add_argument(
        "--allow-missing-report",
        action="store_true",
        help="Skip /workspace/report.md check (for offline calibration replay).",
    )
    args = parser.parse_args()
    results = args.results.expanduser().resolve()
    workspace = args.workspace.expanduser().resolve()

    try:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        experiment, metrics, result = grade_run(
            spec, workspace, results, require_report=not args.allow_missing_report
        )
        write_json(results / "experiment_metrics.json", experiment)
        write_json(results / "metrics.json", metrics)
        write_json(results / "result.json", result)
        if metrics["errors"]:
            print("; ".join(metrics["errors"]), file=sys.stderr)
        return 0 if result["passed"] else 1
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        metrics = {
            "score": 0.0,
            "case_score": 0.0,
            "passed": False,
            "errors": [f"verifier error: {exc}"],
            "deterministic": True,
            "judge_used": False,
        }
        result = {"passed": False, "score": 0.0, "metrics": metrics}
        try:
            write_json(results / "metrics.json", metrics)
            write_json(results / "result.json", result)
        except OSError:
            pass
        print(metrics["errors"][0], file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

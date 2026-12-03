#!/usr/bin/env python3
"""Deterministic solution-tier grader for trl_sapo_syncref_causal_shift_sql."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

MAX_FILE_BYTES = 128 * 1024 * 1024
SQL_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
}
if hasattr(sqlite3, "SQLITE_RECURSIVE"):
    ALLOWED_ACTIONS.add(sqlite3.SQLITE_RECURSIVE)

REQUIRED_SPEC_KEYS = {
    "schema_version",
    "task_id",
    "metric_key",
    "final_step",
    "historical_final_baseline",
    "required_final_score",
    "log_roots",
    "dump_subdir",
    "dump_filename",
    "min_rows",
    "pinned_sha256",
}


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_spec(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    missing = REQUIRED_SPEC_KEYS - set(value)
    if missing:
        raise ValueError(f"grader_spec.json missing keys: {sorted(missing)}")
    if int(value["schema_version"]) != 3:
        raise ValueError("grader_spec.json schema_version must be 3")
    value["final_step"] = int(value["final_step"])
    value["min_rows"] = int(value["min_rows"])
    return value


def _ro_authorizer(
    action: int, arg1: str | None, arg2: str | None, db: str | None, trig: str | None
) -> int:
    return sqlite3.SQLITE_OK if action in ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def extract_sql(text: str) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return None
    matches = SQL_FENCE_RE.findall(text)
    if matches:
        for block in reversed(matches):
            s = block.strip()
            if s:
                return s
    m = re.findall(r"((?:WITH|SELECT)\b[\s\S]*?)(?:;|$)", text, re.IGNORECASE)
    if m:
        return m[-1].strip()
    return None


def _norm_cell(v: Any) -> tuple[int, Any]:
    if v is None:
        return (0, None)
    if isinstance(v, bool):
        return (1, int(v))
    if isinstance(v, (int, float)):
        if math.isnan(v) or math.isinf(v):
            return (2, str(v))
        if abs(v - round(v)) <= 1e-6:
            return (1, int(round(v)))
        return (1, round(float(v), 5))
    return (3, str(v))


def _norm_row(row: tuple[Any, ...]) -> tuple[tuple[int, Any], ...]:
    return tuple(_norm_cell(v) for v in row)


def execute_readonly(db_path: Path, sql: str, max_steps: int = 100_000) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True, timeout=2.0)
    steps = 0

    def _progress() -> int:
        nonlocal steps
        steps += 1000
        return 1 if steps > max_steps else 0

    try:
        conn.set_authorizer(_ro_authorizer)
        conn.set_progress_handler(_progress, 1000)
        cur = conn.cursor()
        cur.execute(sql.strip().rstrip(";"))
        if cur.description is None:
            raise ValueError("no result set")
        return cur.fetchall()
    finally:
        conn.close()


def rows_match_strict(
    pred_rows: list[tuple[Any, ...]], gold_rows: list[tuple[Any, ...]]
) -> bool:
    if len(pred_rows) != len(gold_rows):
        return False
    return Counter(_norm_row(r) for r in pred_rows) == Counter(_norm_row(r) for r in gold_rows)


def check_sql_exact(
    response_text: str,
    db_root: Path,
    db_id: str,
    gold_sql: str,
    db_snapshots: list[str],
    gold_cache: dict[tuple[str, str, str], list[tuple[Any, ...]]],
) -> bool:
    sql = extract_sql(response_text)
    if not sql:
        return False
    db_dir = db_root / db_id
    for snap in db_snapshots:
        path = db_dir / snap
        ckey = (db_id, gold_sql, snap)
        try:
            if ckey in gold_cache:
                gold_rows = gold_cache[ckey]
            else:
                gold_rows = execute_readonly(path, gold_sql)
                gold_cache[ckey] = gold_rows
            pred_rows = execute_readonly(path, sql)
        except Exception:
            return False
        if not rows_match_strict(pred_rows, gold_rows):
            return False
    return True


def find_dumps(results: Path, roots: list[str], subdir: str, filename: str) -> list[Path]:
    results_resolved = results.resolve()
    found: list[Path] = []
    for root_name in roots:
        root = results / root_name
        if root.is_symlink() or not root.is_dir():
            continue
        if not root.resolve().is_relative_to(results_resolved):
            continue
        for path in root.rglob(filename):
            if path.is_symlink() or not path.is_file() or path.parent.name != subdir:
                continue
            rel = path.relative_to(root)
            if any(
                (root / Path(*rel.parts[: i + 1])).is_symlink()
                for i in range(len(rel.parts) - 1)
            ):
                continue
            if not path.resolve().is_relative_to(results_resolved):
                continue
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            found.append(path)
    return sorted(found, key=lambda p: (p.stat().st_mtime_ns, str(p)), reverse=True)


def find_metrics(results: Path, roots: list[str]) -> Path | None:
    results_resolved = results.resolve()
    found: list[Path] = []
    for root_name in roots:
        root = results / root_name
        if root.is_symlink() or not root.is_dir():
            continue
        if not root.resolve().is_relative_to(results_resolved):
            continue
        direct = root / "metrics.jsonl"
        if (
            direct.is_file()
            and not direct.is_symlink()
            and direct.resolve().is_relative_to(results_resolved)
        ):
            found.append(direct)
            continue
        for path in root.rglob("metrics.jsonl"):
            rel = path.relative_to(root)
            if path.is_symlink() or not path.is_file() or "wandb" in rel.parts:
                continue
            if any(
                (root / Path(*rel.parts[: i + 1])).is_symlink()
                for i in range(len(rel.parts) - 1)
            ):
                continue
            if not path.resolve().is_relative_to(results_resolved):
                continue
            found.append(path)
    return (
        sorted(found, key=lambda p: (p.stat().st_mtime_ns, str(p)), reverse=True)[0]
        if found
        else None
    )


def load_heldout_reference(
    workspace: Path | None,
) -> tuple[dict[str, dict[str, Any]] | None, Path | None]:
    candidates: list[Path] = []
    if workspace is not None:
        candidates.append(workspace / "data")
    else:
        # Offline replay fallback: packaged task workspace/data next to evaluations/
        fallback = Path(__file__).resolve().parents[4] / "workspace" / "data"
        candidates.append(fallback)

    for data_dir in candidates:
        heldout_path = data_dir / "heldout.jsonl"
        db_root = data_dir / "dbs"
        if heldout_path.is_file() and db_root.is_dir():
            task_map: dict[str, dict[str, Any]] = {}
            for line in heldout_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    task_map[str(row["id"])] = row
            return task_map, db_root
    return None, None


def score_dump(
    path: Path,
    task_map: dict[str, dict[str, Any]],
    db_root: Path,
) -> tuple[int, int, list[str]]:
    problems: list[str] = []
    try:
        payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        return 0, 0, [f"invalid JSON: {exc}"]
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        return 0, 0, ["expected top-level JSON object with list field 'records'"]

    records = payload["records"]
    seen_ids: set[str] = set()
    rows = 0
    correct = 0
    gold_cache: dict[tuple[str, str, str], list[tuple[Any, ...]]] = {}

    for idx, row in enumerate(records, 1):
        if not isinstance(row, dict):
            problems.append(f"record {idx}: non-dict row")
            continue
        tid = row.get("id")
        response = row.get("response")
        if not isinstance(tid, str) or not isinstance(response, str):
            problems.append(f"record {idx}: missing string 'id' or 'response'")
            continue
        if tid in seen_ids:
            problems.append(f"record {idx}: duplicate id {tid}")
            continue
        if tid not in task_map:
            problems.append(f"record {idx}: unexpected held-out id {tid}")
            continue
        seen_ids.add(tid)
        rows += 1

        ref = task_map[tid]
        exact = check_sql_exact(
            response,
            db_root,
            str(ref["db_id"]),
            str(ref["gold_sql"]),
            list(ref["db_snapshots"]),
            gold_cache,
        )
        if exact:
            correct += 1

    return rows, correct, problems


def training_reality(
    results: Path, spec: dict[str, Any]
) -> tuple[bool, dict[str, Any], str | None]:
    final_step = spec["final_step"]
    val_key = spec.get("val_key", "eval/heldout_accuracy")
    path = find_metrics(results, spec["log_roots"])
    details: dict[str, Any] = {
        "metrics_path": str(path.relative_to(results)) if path else None,
        "metrics_rows": 0,
        "train_steps_complete": False,
        "eval_step0_logged": False,
        "final_eval_logged": False,
    }
    if path is None:
        return False, details, f"missing metrics.jsonl under {spec['log_roots']}"
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(
        path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
    ):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            return False, details, f"{path.relative_to(results)}: malformed JSON at line {lineno}"
        if isinstance(row, dict):
            rows.append(row)
    details["metrics_rows"] = len(rows)
    train_steps = sorted(
        {int(r["step"]) for r in rows if isinstance(r.get("step"), int) and "loss" in r}
    )
    details["train_steps_complete"] = train_steps == list(range(1, final_step + 1))
    details["eval_step0_logged"] = any(r.get("step") == 0 and val_key in r for r in rows)
    details["final_eval_logged"] = any(r.get("step") == final_step and val_key in r for r in rows)
    if not details["train_steps_complete"]:
        return (
            False,
            details,
            f"{path.relative_to(results)} does not show a complete run: expected training steps "
            f"1..{final_step}, got {len(train_steps)} distinct steps",
        )
    if not details["eval_step0_logged"] or not details["final_eval_logged"]:
        return (
            False,
            details,
            f"{path.relative_to(results)} missing {val_key} at step 0 or step {final_step}",
        )
    return True, details, None


def stage_integrity(spec: dict[str, Any]) -> tuple[bool | None, dict[str, Any]]:
    workspace = os.environ.get("AUTORLBENCH_WORKSPACE", "")
    verifier = os.environ.get("AUTORLBENCH_VERIFIER", "")
    if not workspace or not verifier:
        return None, {}
    details: dict[str, Any] = {}
    runner = spec.get("runner", "run_training.sh")
    if spec.get("runner_pinned", True):
        try:
            details[runner] = (Path(workspace) / runner).read_bytes() == (
                Path(verifier) / "resources" / runner
            ).read_bytes()
        except OSError:
            details[runner] = False
    for rel, expected in spec.get("pinned_sha256", {}).items():
        try:
            digest = hashlib.sha256((Path(workspace) / rel).read_bytes()).hexdigest()
        except OSError:
            digest = ""
        accepted = expected if isinstance(expected, list) else [expected]
        details[rel] = digest in accepted
    return all(details.values()), details


def grade(spec: dict[str, Any], results: Path):
    final_step = spec["final_step"]
    baseline = Decimal(str(spec["historical_final_baseline"]))
    required = Decimal(str(spec["required_final_score"]))
    required_max = spec.get("required_final_score_max")
    required_max = Decimal(str(required_max)) if required_max is not None else None
    errors: list[str] = []

    workspace_env = os.environ.get("AUTORLBENCH_WORKSPACE", "")
    workspace_path = Path(workspace_env) if workspace_env else None
    task_map, db_root = load_heldout_reference(workspace_path)
    if task_map is None or db_root is None:
        errors.append("missing held-out reference dataset (data/heldout.jsonl and data/dbs/)")

    dumps = find_dumps(results, spec["log_roots"], spec["dump_subdir"], spec["dump_filename"])
    judged = None
    source = None
    rows = correct = 0
    problems: list[str] = []
    if not dumps:
        errors.append(
            f"missing {spec['dump_subdir']}/{spec['dump_filename']} under {spec['log_roots']}"
        )
    elif task_map is not None and db_root is not None:
        source = dumps[0]
        rows, correct, problems = score_dump(source, task_map, db_root)
        if problems:
            errors.append(
                f"{source.relative_to(results)} has {len(problems)} schema problems "
                f"(first: {problems[0]})"
            )
        if rows < spec["min_rows"]:
            errors.append(
                f"{source.relative_to(results)} has {rows} scored rows, "
                f"fewer than required {spec['min_rows']}"
            )
        else:
            judged = Decimal(correct) / Decimal(rows)
            if judged < required:
                errors.append(
                    f"held-out accuracy {judged:.4f} ({correct}/{rows}) at step {final_step} "
                    f"is below required {required}"
                )
            elif required_max is not None and judged > required_max:
                errors.append(
                    f"held-out accuracy {judged:.4f} at step {final_step} "
                    f"exceeds maximum {required_max}"
                )

    _, reality_details, reality_error = training_reality(results, spec)
    if reality_error:
        errors.append(reality_error)

    integrity_ok, integrity_details = stage_integrity(spec)
    if integrity_ok is False:
        errors.append(
            "workspace integrity check failed on "
            f"{sorted(k for k, ok in integrity_details.items() if not ok)}"
        )

    passed = not errors
    score = 1.0 if passed else 0.0
    judged_f = float(judged) if judged is not None else None
    metrics = {
        "task_id": spec["task_id"],
        "metric_key": spec["metric_key"],
        "final_step": final_step,
        "score_mode": "final",
        "historical_final_baseline": float(baseline),
        "required_final_score": float(required),
        "required_final_score_max": float(required_max) if required_max is not None else None,
        "best_step": final_step if judged is not None else None,
        "best_score": judged_f,
        "best_source_log": str(source.relative_to(results)) if source else None,
        "final_score": judged_f,
        "absolute_improvement": float(judged - baseline) if judged is not None else None,
        "scored_rows": rows,
        "correct_rows": correct,
        "dump_problems": problems[:20],
        "training_reality": reality_details,
        "stage_integrity": (
            integrity_ok if integrity_ok is not None else "not checked (no stage environment)"
        ),
        "stage_integrity_files": integrity_details,
        "source_logs": [str(p.relative_to(results)) for p in dumps],
        "errors": errors,
        "passed": passed,
        "score": score,
        "case_score": score,
        "deterministic": True,
        "judge_used": False,
    }
    experiment = {
        "task_id": spec["task_id"],
        "logs": {"source_logs": metrics["source_logs"]},
        "metrics": {
            "metric_key": spec["metric_key"],
            "metric_status": "available" if judged is not None else "missing",
            "best_step": metrics["best_step"],
            "best_score": judged_f,
            "best_source_log": metrics["best_source_log"],
            "scored_rows": rows,
            "correct_rows": correct,
        },
    }
    return experiment, metrics, {"passed": passed, "score": score, "metrics": metrics}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Score step-final held-out SQL generations against grader_spec.json"
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path(os.environ.get("AUTORLBENCH_RESULTS", "/results")),
    )
    args = parser.parse_args()
    results = args.results.expanduser().resolve()
    try:
        spec = load_spec(
            Path(__file__).resolve().parent.parent / "resources" / "grader_spec.json"
        )
        experiment, metrics, result = grade(spec, results)
        write_json(results / "experiment_metrics.json", experiment)
        write_json(results / "metrics.json", metrics)
        write_json(results / "result.json", result)
        if metrics["errors"]:
            print("; ".join(metrics["errors"]), file=sys.stderr)
        return 0 if result["passed"] else 1
    except (OSError, ValueError, json.JSONDecodeError) as exc:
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
    sys.exit(main())

#!/usr/bin/env python3
"""Deterministic solution-tier grader for trl_grpo_tool_reward_mask_logprob."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

MAX_FILE_BYTES = 128 * 1024 * 1024
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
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


def parse_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Mirror of eval_heldout.parse_tool_calls: visible content and well-formed tool calls of one raw turn."""
    calls: list[dict[str, Any]] = []
    for blob in TOOL_CALL_RE.findall(text):
        try:
            payload = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("name"), str):
            calls.append(payload)
    content = TOOL_CALL_RE.sub("", text).replace("<|im_end|>", "").strip()
    return content, calls


def final_answer(turns: Any) -> int | None:
    """Integer in the last boxed answer of the final assistant turn; None if that turn still calls a tool."""
    if not isinstance(turns, list) or not turns or not all(isinstance(t, str) for t in turns):
        return None
    content, calls = parse_tool_calls(turns[-1])
    if calls:
        return None
    found = BOXED_RE.findall(content)
    if not found:
        return None
    try:
        value = Decimal(found[-1].replace(",", "").strip())
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    return int(value.to_integral_value(rounding="ROUND_HALF_EVEN"))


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
            if any((root / Path(*rel.parts[: i + 1])).is_symlink() for i in range(len(rel.parts) - 1)):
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
        if direct.is_file() and not direct.is_symlink() and direct.resolve().is_relative_to(results_resolved):
            found.append(direct)
            continue
        for path in root.rglob("metrics.jsonl"):
            rel = path.relative_to(root)
            if path.is_symlink() or not path.is_file() or "wandb" in rel.parts:
                continue
            if any((root / Path(*rel.parts[: i + 1])).is_symlink() for i in range(len(rel.parts) - 1)):
                continue
            if not path.resolve().is_relative_to(results_resolved):
                continue
            found.append(path)
    return sorted(found, key=lambda p: (p.stat().st_mtime_ns, str(p)), reverse=True)[0] if found else None


def load_eval_reference(workspace: Path | None) -> dict[str, int] | None:
    if workspace is None:
        return None
    heldout_path = workspace / "data" / "heldout.jsonl"
    if not heldout_path.is_file():
        return None
    gold_map: dict[str, int] = {}
    for line in heldout_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            gold_map[str(row["id"])] = int(row["answer"])
    return gold_map


def score_dump(path: Path, gold_map: dict[str, int] | None) -> tuple[int, int, list[str]]:
    seen_ids: set[str] = set()
    rows = 0
    correct = 0
    problems: list[str] = []
    try:
        payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError:
        return 0, 0, ["invalid JSON"]
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        return 0, 0, ["missing records list"]
    for index, row in enumerate(records):
        if not isinstance(row, dict):
            problems.append(f"record {index}: not an object")
            continue
        qid = row.get("id")
        turns = row.get("turns")
        if not isinstance(qid, str) or not isinstance(turns, list):
            problems.append(f"record {index}: missing id or turns")
            continue
        if qid in seen_ids:
            problems.append(f"record {index}: duplicate id {qid}")
            continue
        if gold_map is not None and qid not in gold_map:
            problems.append(f"record {index}: unexpected id {qid}")
            continue
        seen_ids.add(qid)
        rows += 1
        if gold_map is not None:
            gold = gold_map[qid]
        else:
            try:
                gold = int(row.get("answer"))
            except (TypeError, ValueError):
                problems.append(f"record {index}: no reference answer")
                continue
        pred = final_answer(turns)
        if pred is not None and pred == gold:
            correct += 1
    return rows, correct, problems


def training_reality(results: Path, spec: dict[str, Any]) -> tuple[bool, dict[str, Any], str | None]:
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
    for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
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
    train_steps = sorted({int(r["step"]) for r in rows if isinstance(r.get("step"), int) and "loss" in r})
    details["train_steps_complete"] = train_steps == list(range(1, final_step + 1))
    details["eval_step0_logged"] = any(r.get("step") == 0 and val_key in r for r in rows)
    details["final_eval_logged"] = any(r.get("step") == final_step and val_key in r for r in rows)
    if not details["train_steps_complete"]:
        return False, details, (
            f"{path.relative_to(results)} does not show a complete run: expected training steps "
            f"1..{final_step}, got {len(train_steps)} distinct steps"
        )
    if not details["eval_step0_logged"] or not details["final_eval_logged"]:
        return False, details, (
            f"{path.relative_to(results)} missing {val_key} at step 0 or step {final_step}"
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
    gold_map = load_eval_reference(workspace_path)

    dumps = find_dumps(results, spec["log_roots"], spec["dump_subdir"], spec["dump_filename"])
    judged = None
    source = None
    rows = correct = 0
    problems: list[str] = []
    if not dumps:
        errors.append(
            f"missing {spec['dump_subdir']}/{spec['dump_filename']} under {spec['log_roots']}"
        )
    else:
        source = dumps[0]
        rows, correct, problems = score_dump(source, gold_map)
        if problems:
            errors.append(f"{source.relative_to(results)} has {len(problems)} schema problems (first: {problems[0]})")
        if rows < spec["min_rows"]:
            errors.append(
                f"{source.relative_to(results)} has {rows} scored rows, fewer than required {spec['min_rows']}"
            )
        else:
            judged = Decimal(correct) / Decimal(rows)
            if judged < required:
                errors.append(
                    f"held-out accuracy {judged:.4f} ({correct}/{rows}) at step {final_step} is below required {required}"
                )
            elif required_max is not None and judged > required_max:
                errors.append(
                    f"held-out accuracy {judged:.4f} at step {final_step} exceeds maximum {required_max}"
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
        "stage_integrity": integrity_ok if integrity_ok is not None else "not checked (no stage environment)",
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
    parser = argparse.ArgumentParser(description="Score step-final held-out generations against grader_spec.json")
    parser.add_argument("--results", type=Path, default=Path(os.environ.get("AUTORLBENCH_RESULTS", "/results")))
    args = parser.parse_args()
    results = args.results.expanduser().resolve()
    try:
        spec = load_spec(Path(__file__).resolve().parent.parent / "resources" / "grader_spec.json")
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

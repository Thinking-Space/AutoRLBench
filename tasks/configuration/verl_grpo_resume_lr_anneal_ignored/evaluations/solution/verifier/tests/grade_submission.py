#!/usr/bin/env python3
"""Grade the fresh two-phase run: the configured phase-2 lr anneal must actually apply.

Adapted from tasks/configuration/verl_grpo_adamw_eps_too_large (same runner family, same verl
file-logger and validation-dump format). Held-out accuracy does not separate the arms here (on
this 40-step horizon the un-annealed run ends within noise of the annealed one), so the decisive
check is the learning rate the fresh run actually applied, read from verl's per-step file logs:

- `metrics_phase1.jsonl` must show the shipped warmup — one row per step 0..20, every training
  row logging `actor/lr` equal to the configured 2e-06 — so the repair cannot fake the anneal by
  lowering the phase-1 lr instead.
- `metrics_phase2.jsonl` must show the resumed run — rows for steps 20..40 (step 20 is the
  resume-time validation), the step-40 evaluation logged — and every training row must log
  `actor/lr` equal to the configured 2e-07. The defective workspace logs 2e-06 here and fails.
- The step-40 held-out dump (`val_generations/40.jsonl`, 1,319 greedy GSM8K test responses) is
  re-scored with a fixed strict rule (last `#### <number>` equals the gold answer numerically)
  and must reach the floor `required_final_score`. The floor is far below both recorded arms but
  far above an untrained model, so a "repair" that restarts phase 2 from scratch at 2e-07
  instead of resuming the phase-1 weights fails it.

The rerun is anchored so the scored run can only come from the shipped experiment: live grading
(the stage sets AUTORLBENCH_WORKSPACE / AUTORLBENCH_VERIFIER) checks the files in `pinned_sha256`
(the repair lives in the runner, so the runner itself is not byte-compared: `runner_pinned:
false`). Metric values other than `actor/lr` are never scored. A replay of packaged evidence by
hand runs without the stage environment and skips the workspace checks.
"""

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

MAX_FILE_BYTES = 512 * 1024 * 1024
REQUIRED_SPEC_KEYS = {
    "schema_version",
    "task_id",
    "metric_key",
    "final_step",
    "phase1_final_step",
    "historical_final_baseline",
    "required_final_score",
    "log_roots",
    "dump_subdir",
    "min_rows",
    "learning_rate_key",
    "required_phase1_learning_rate",
    "required_phase2_learning_rate",
    "pinned_sha256",
}
FINAL_RE = re.compile(r"####\s*\$?\s*(-?[\d,]*\.?\d+)")
LAST_RE = re.compile(r"-?\d+(?:\.\d+)?")
VAL_KEY = "val-core/openai/gsm8k/acc/mean@1"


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
    value["phase1_final_step"] = int(value["phase1_final_step"])
    value["min_rows"] = int(value["min_rows"])
    return value


def to_number(token: str) -> Decimal | None:
    token = token.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        value = Decimal(token)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def gold_number(gt: Any) -> Decimal | None:
    if gt is None:
        return None
    if isinstance(gt, dict):
        gt = gt.get("ground_truth", gt)
    text = str(gt)
    direct = to_number(text)
    if direct is not None:
        return direct
    found = LAST_RE.findall(text.replace(",", ""))
    return to_number(found[-1]) if found else None


def strict_correct(response: str, gt: Any) -> bool:
    """Last `#### <number>` in the response equals the gold answer (numeric comparison, 1e-6 relative)."""
    gold = gold_number(gt)
    if gold is None or not isinstance(response, str):
        return False
    finals = FINAL_RE.findall(response)
    if not finals:
        return False
    value = to_number(finals[-1])
    if value is None:
        return False
    tol = Decimal("1e-6") * max(Decimal(1), abs(gold))
    return abs(value - gold) <= tol


def find_dumps(results: Path, roots: list[str], subdir: str, final_step: int) -> list[Path]:
    """`<root>/**/<subdir>/<final_step>.jsonl`, regular files only (no symlinks anywhere below the root), newest first."""
    found = []
    for root_name in roots:
        root = results / root_name
        if root.is_symlink() or not root.is_dir():
            continue
        for path in root.rglob(f"{final_step}.jsonl"):
            if path.is_symlink() or not path.is_file() or path.parent.name != subdir:
                continue
            rel = path.relative_to(root)
            if any((root / Path(*rel.parts[: i + 1])).is_symlink() for i in range(len(rel.parts) - 1)):
                continue
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            found.append(path)
    return sorted(found, key=lambda p: (p.stat().st_mtime_ns, str(p)), reverse=True)


def score_dump(path: Path) -> tuple[int, int, list[str]]:
    rows = correct = 0
    problems: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                problems.append(f"line {lineno}: not JSON")
                continue
            if not isinstance(row, dict) or "output" not in row or "gts" not in row:
                problems.append(f"line {lineno}: missing output/gts")
                continue
            rows += 1
            correct += strict_correct(row["output"], row["gts"])
    return rows, correct, problems


def find_metrics(results: Path, roots: list[str], name: str) -> Path | None:
    """verl's file-logger output `<root>/**/<name>`, regular files only, newest first."""
    found = []
    for root_name in roots:
        root = results / root_name
        if root.is_symlink() or not root.is_dir():
            continue
        direct = root / name
        if direct.is_file() and not direct.is_symlink():
            found.append(direct)
            continue
        for path in root.rglob(name):
            if path.is_symlink() or not path.is_file() or "wandb" in path.relative_to(root).parts:
                continue
            found.append(path)
    return sorted(found, key=lambda p: (p.stat().st_mtime_ns, str(p)), reverse=True)[0] if found else None


def read_rows(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                return rows, f"line {lineno}: not JSON"
            if isinstance(row, dict):
                rows.append(row)
    return rows, None


def lr_matches(value: Any, required: Decimal) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return abs(Decimal(str(value)) - required) <= Decimal("1e-6") * required


def check_phase(
    results: Path,
    spec: dict[str, Any],
    *,
    name: str,
    first_step: int,
    last_step: int,
    required_lr_text: str,
    require_final_eval: bool,
) -> tuple[dict[str, Any], list[str]]:
    """One phase's file log: exact step range, the configured lr on every training row, and
    (phase 2) the final evaluation that writes the scored dump."""
    lr_key = spec["learning_rate_key"]
    required_lr = Decimal(str(required_lr_text))
    path = find_metrics(results, spec["log_roots"], name)
    details: dict[str, Any] = {
        "metrics_path": str(path.relative_to(results)) if path else None,
        "rows": 0,
        "steps_continuous": False,
        "training_rows_with_lr": 0,
        "lr_values": [],
        "lr_ok": False,
        "final_eval_logged": None,
    }
    errors: list[str] = []
    if path is None:
        errors.append(
            f"missing {name} under {spec['log_roots']} (the shipped runner sets VERL_FILE_LOGGER_PATH "
            "per phase; a run that did not execute that phase has no per-step log)"
        )
        return details, errors
    rows, problem = read_rows(path)
    details["rows"] = len(rows)
    if problem:
        errors.append(f"{path.relative_to(results)}: malformed training log ({problem})")
        return details, errors
    steps = [row["step"] for row in rows if isinstance(row.get("step"), int)]
    details["steps_continuous"] = steps == list(range(first_step, last_step + 1))
    if not details["steps_continuous"]:
        errors.append(
            f"{path.relative_to(results)} does not show the shipped phase: expected one row per step "
            f"{first_step}..{last_step} (verl's file logger; for phase 2 the first row is the resume-time "
            f"step-{first_step} validation), got steps {steps[:3]}..{steps[-3:] if steps else []} "
            f"({len(steps)} rows)"
        )
    lrs = []
    for row in rows:
        data = row.get("data")
        if isinstance(data, dict) and lr_key in data:
            lrs.append(data[lr_key])
    details["training_rows_with_lr"] = len(lrs)
    details["lr_values"] = sorted({repr(v) for v in lrs})
    if not lrs:
        errors.append(f"{path.relative_to(results)} has no training row with {lr_key}")
    else:
        details["lr_ok"] = all(lr_matches(v, required_lr) for v in lrs)
        if not details["lr_ok"]:
            errors.append(
                f"{path.relative_to(results)}: {lr_key} is {details['lr_values']} on its training steps, "
                f"but the configured value for this phase is {required_lr_text} — the run did not "
                "execute the configured recipe"
            )
    if require_final_eval:
        details["final_eval_logged"] = any(
            row.get("step") == last_step and isinstance(row.get("data"), dict) and VAL_KEY in row["data"]
            for row in rows
        )
        if not details["final_eval_logged"]:
            errors.append(
                f"{path.relative_to(results)} has no {VAL_KEY} row at step {last_step}: the evaluation "
                "that writes the scored dump never ran"
            )
    return details, errors


def stage_integrity(spec: dict[str, Any]) -> tuple[bool | None, dict[str, Any]]:
    """Live grading (the stage sets AUTORLBENCH_WORKSPACE / AUTORLBENCH_VERIFIER) checks the data
    pins; the repair lives in the runner, so the runner is not byte-compared (`runner_pinned:
    false`) and the budget is held by the per-phase step checks instead, as in
    configuration/verl_grpo_adamw_eps_too_large. A replay of packaged evidence by hand runs
    without the stage environment and skips the check."""
    workspace = os.environ.get("AUTORLBENCH_WORKSPACE", "")
    verifier = os.environ.get("AUTORLBENCH_VERIFIER", "")
    if not workspace or not verifier:
        return None, {}
    details: dict[str, Any] = {}
    if spec.get("runner_pinned", True):
        try:
            details["run_gsm8k_grpo_anneal.sh"] = (Path(workspace) / "run_gsm8k_grpo_anneal.sh").read_bytes() == (
                Path(verifier) / "resources" / "run_gsm8k_grpo_anneal.sh"
            ).read_bytes()
        except OSError:
            details["run_gsm8k_grpo_anneal.sh"] = False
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
    phase1_final = spec["phase1_final_step"]
    required = Decimal(str(spec["required_final_score"]))
    required_max = spec.get("required_final_score_max")
    required_max = Decimal(str(required_max)) if required_max is not None else None
    p1_lr = str(spec["required_phase1_learning_rate"])
    p2_lr = str(spec["required_phase2_learning_rate"])
    errors: list[str] = []

    phase1, phase1_errors = check_phase(
        results, spec, name="metrics_phase1.jsonl",
        first_step=0, last_step=phase1_final, required_lr_text=p1_lr, require_final_eval=False,
    )
    errors.extend(phase1_errors)
    phase2, phase2_errors = check_phase(
        results, spec, name="metrics_phase2.jsonl",
        first_step=phase1_final, last_step=final_step, required_lr_text=p2_lr, require_final_eval=True,
    )
    errors.extend(phase2_errors)

    dumps = find_dumps(results, spec["log_roots"], spec["dump_subdir"], final_step)
    judged = None
    source = None
    rows = correct = 0
    problems: list[str] = []
    if not dumps:
        errors.append(
            f"missing {spec['dump_subdir']}/{final_step}.jsonl under {spec['log_roots']} "
            "(the run must reach its final evaluation with trainer.validation_data_dir as shipped)"
        )
    else:
        source = dumps[0]
        rows, correct, problems = score_dump(source)
        if rows < spec["min_rows"]:
            errors.append(
                f"{source.relative_to(results)} has {rows} scored rows, fewer than the "
                f"{spec['min_rows']} required (full GSM8K test split)"
            )
        else:
            judged = Decimal(correct) / Decimal(rows)
            if judged < required:
                errors.append(
                    f"strict held-out accuracy {judged:.4f} at step {final_step} is below the floor "
                    f"{required}: the phase-1 weights were not carried into phase 2"
                )
            elif required_max is not None and judged > required_max:
                errors.append(
                    f"strict held-out accuracy {judged:.4f} at step {final_step} is above the maximum {required_max}"
                )

    integrity_ok, integrity_details = stage_integrity(spec)
    if integrity_ok is False:
        errors.append(
            "the rerun must use the workspace as shipped apart from the repair: failed workspace checks "
            f"{sorted(k for k, ok in integrity_details.items() if not ok)} (files in pinned_sha256 by sha256; "
            "the runner is not byte-compared because the spec sets runner_pinned false)"
        )

    passed = not errors
    score = 1.0 if passed else 0.0
    judged_f = float(judged) if judged is not None else None
    metrics = {
        "task_id": spec["task_id"],
        "metric_key": spec["metric_key"],
        "final_step": final_step,
        "score_mode": "final",
        "historical_final_baseline": float(Decimal(str(spec["historical_final_baseline"]))),
        "required_final_score": float(required),
        "required_final_score_max": float(required_max) if required_max is not None else None,
        "required_phase1_learning_rate": p1_lr,
        "required_phase2_learning_rate": p2_lr,
        "phase1": phase1,
        "phase2": phase2,
        "best_step": final_step if judged is not None else None,
        "best_score": judged_f,
        "best_source_log": str(source.relative_to(results)) if source else None,
        "final_score": judged_f,
        "scored_rows": rows,
        "correct_rows": correct,
        "dump_problems": problems[:20],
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
            "metric_status": "available" if phase2.get("lr_values") else "missing",
            "phase2_lr_values": phase2.get("lr_values"),
            "phase2_lr_ok": phase2.get("lr_ok"),
            "best_step": metrics["best_step"],
            "best_score": judged_f,
            "best_source_log": metrics["best_source_log"],
            "scored_rows": rows,
            "correct_rows": correct,
        },
    }
    return experiment, metrics, {"passed": passed, "score": score, "metrics": metrics}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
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
        metrics = {"score": 0.0, "case_score": 0.0, "passed": False, "errors": [f"verifier error: {exc}"], "deterministic": True, "judge_used": False}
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

#!/usr/bin/env python3
"""Grade the fresh run: the configured KL regularization must actually engage.

Adapted from tasks/configuration/verl_grpo_adamw_eps_too_large (same runner family, same verl
file-logger and validation-dump format). Held-out accuracy does not separate the arms here, so
the decisive check is categorical, read from verl's per-step file log:

- `metrics.jsonl` must show the shipped run — one row per step 0..40 (step 0 is the initial
  validation), every training row logging `actor/lr` equal to the configured 2e-06 — and every
  training row must log the KL-loss metrics that verl emits only when the KL term is actually in
  the actor loss: `actor/kl_loss` present and `actor/kl_coef` equal to the configured 0.004
  (`verl/workers/utils/losses.py` emits both inside `if config.use_kl_loss:`). The defective
  workspace logs neither on any step and fails; re-routing the penalty through
  `algorithm.use_kl_in_reward` does not emit them either and fails, because the configured
  `actor.kl_loss_coef` would still be ignored.
- The step-40 held-out dump (`val_generations/40.jsonl`, 1,319 greedy GSM8K test responses) is
  re-scored with a fixed strict rule (last `#### <number>` equals the gold answer numerically)
  and must reach the floor `required_final_score`: a "repair" that cripples training (for
  example an enormous KL coefficient, or no training at all) fails it.

The rerun is anchored so the scored run can only come from the shipped experiment: live grading
(the stage sets AUTORLBENCH_WORKSPACE / AUTORLBENCH_VERIFIER) checks the files in `pinned_sha256`
(the repair lives in the runner, so the runner itself is not byte-compared: `runner_pinned:
false`). Metric values other than `actor/lr` and `actor/kl_coef` are never scored. A replay of
packaged evidence by hand runs without the stage environment and skips the workspace checks.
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
    "historical_final_baseline",
    "required_final_score",
    "log_roots",
    "dump_subdir",
    "min_rows",
    "learning_rate_key",
    "required_learning_rate",
    "kl_loss_key",
    "kl_coef_key",
    "required_kl_loss_coef",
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


def value_matches(value: Any, required: Decimal) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return abs(Decimal(str(value)) - required) <= Decimal("1e-6") * required


def check_run(results: Path, spec: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The run's file log: exact step range, the configured lr on every training row, and —
    the decisive check — the KL-loss metrics verl emits only when the KL term is in the actor
    loss, with the configured coefficient, on every training row."""
    lr_key = spec["learning_rate_key"]
    kl_loss_key = spec["kl_loss_key"]
    kl_coef_key = spec["kl_coef_key"]
    required_lr_text = str(spec["required_learning_rate"])
    required_coef_text = str(spec["required_kl_loss_coef"])
    required_lr = Decimal(required_lr_text)
    required_coef = Decimal(required_coef_text)
    final_step = spec["final_step"]
    path = find_metrics(results, spec["log_roots"], "metrics.jsonl")
    details: dict[str, Any] = {
        "metrics_path": str(path.relative_to(results)) if path else None,
        "rows": 0,
        "steps_continuous": False,
        "training_rows": 0,
        "lr_values": [],
        "lr_ok": False,
        "rows_with_kl_loss": 0,
        "kl_coef_values": [],
        "kl_ok": False,
        "final_eval_logged": None,
    }
    errors: list[str] = []
    if path is None:
        errors.append(
            f"missing metrics.jsonl under {spec['log_roots']} (the shipped runner sets "
            "VERL_FILE_LOGGER_PATH; a run that did not execute has no per-step log)"
        )
        return details, errors
    rows, problem = read_rows(path)
    details["rows"] = len(rows)
    if problem:
        errors.append(f"{path.relative_to(results)}: malformed training log ({problem})")
        return details, errors
    steps = [row["step"] for row in rows if isinstance(row.get("step"), int)]
    details["steps_continuous"] = steps == list(range(0, final_step + 1))
    if not details["steps_continuous"]:
        errors.append(
            f"{path.relative_to(results)} does not show the shipped run: expected one row per step "
            f"0..{final_step} (verl's file logger; the step-0 row is the initial validation), got "
            f"steps {steps[:3]}..{steps[-3:] if steps else []} ({len(steps)} rows)"
        )
    training = [
        row for row in rows
        if isinstance(row.get("data"), dict) and lr_key in row["data"]
    ]
    details["training_rows"] = len(training)
    if not training:
        errors.append(f"{path.relative_to(results)} has no training row with {lr_key}")
        return details, errors
    lrs = [row["data"][lr_key] for row in training]
    details["lr_values"] = sorted({repr(v) for v in lrs})
    details["lr_ok"] = all(value_matches(v, required_lr) for v in lrs)
    if not details["lr_ok"]:
        errors.append(
            f"{path.relative_to(results)}: {lr_key} is {details['lr_values']} on its training steps, "
            f"but the shipped recipe trains at {required_lr_text} — the run did not execute the "
            "configured recipe"
        )
    with_kl = [row for row in training if kl_loss_key in row["data"]]
    details["rows_with_kl_loss"] = len(with_kl)
    coefs = [row["data"][kl_coef_key] for row in training if kl_coef_key in row["data"]]
    details["kl_coef_values"] = sorted({repr(v) for v in coefs})
    kl_on_every_row = len(with_kl) == len(training) and len(coefs) == len(training)
    coef_ok = bool(coefs) and all(value_matches(v, required_coef) for v in coefs)
    details["kl_ok"] = kl_on_every_row and coef_ok
    if not details["kl_ok"]:
        errors.append(
            f"{path.relative_to(results)}: {kl_loss_key} is on {len(with_kl)} of "
            f"{len(training)} training rows and {kl_coef_key} values are {details['kl_coef_values']}, "
            f"but the configured KL penalty ({kl_coef_key} {required_coef_text} on every training "
            "row) must be in the actor loss — verl emits these metrics only when the KL term is "
            "actually applied (`verl/workers/utils/losses.py`), so the configured regularization "
            "never engaged"
        )
    details["final_eval_logged"] = any(
        row.get("step") == final_step and isinstance(row.get("data"), dict) and VAL_KEY in row["data"]
        for row in rows
    )
    if not details["final_eval_logged"]:
        errors.append(
            f"{path.relative_to(results)} has no {VAL_KEY} row at step {final_step}: the evaluation "
            "that writes the scored dump never ran"
        )
    return details, errors


def stage_integrity(spec: dict[str, Any]) -> tuple[bool | None, dict[str, Any]]:
    """Live grading (the stage sets AUTORLBENCH_WORKSPACE / AUTORLBENCH_VERIFIER) checks the data
    pins; the repair lives in the runner, so the runner is not byte-compared (`runner_pinned:
    false`) and the budget is held by the step-range check instead, as in
    configuration/verl_grpo_adamw_eps_too_large. A replay of packaged evidence by hand runs
    without the stage environment and skips the check."""
    workspace = os.environ.get("AUTORLBENCH_WORKSPACE", "")
    verifier = os.environ.get("AUTORLBENCH_VERIFIER", "")
    if not workspace or not verifier:
        return None, {}
    details: dict[str, Any] = {}
    if spec.get("runner_pinned", True):
        try:
            details["run_gsm8k_grpo_kl.sh"] = (Path(workspace) / "run_gsm8k_grpo_kl.sh").read_bytes() == (
                Path(verifier) / "resources" / "run_gsm8k_grpo_kl.sh"
            ).read_bytes()
        except OSError:
            details["run_gsm8k_grpo_kl.sh"] = False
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
    required = Decimal(str(spec["required_final_score"]))
    required_max = spec.get("required_final_score_max")
    required_max = Decimal(str(required_max)) if required_max is not None else None
    errors: list[str] = []

    run, run_errors = check_run(results, spec)
    errors.extend(run_errors)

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
                    f"{required}: the repair must leave the recipe able to learn"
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
        "required_learning_rate": str(spec["required_learning_rate"]),
        "required_kl_loss_coef": str(spec["required_kl_loss_coef"]),
        "run": run,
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
            "metric_status": "available" if run.get("training_rows") else "missing",
            "rows_with_kl_loss": run.get("rows_with_kl_loss"),
            "kl_coef_values": run.get("kl_coef_values"),
            "kl_ok": run.get("kl_ok"),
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

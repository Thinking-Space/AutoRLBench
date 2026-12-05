#!/usr/bin/env python3
"""Grade the fresh rerun of the repaired workspace from its own evaluation records.

The launcher evaluates the policy on the 500 held-out MATH-500 problems before every training
step and writes the generations to
`<log root>/<model_dir>/eval_results_extra_task_MATH-TTT@1/global_steps{N}.json` (N = 0..29, the
policy after N training steps; `model_dir` is the launcher's --save_path). This grader re-scores
the generations of the last ten evaluations with its own rule against its own copy of the
reference answers and passes the run when the mean reaches the required score. It never scores a
logged accuracy or a label stored in the run's output, and it imports no code from the workspace.

Limitation: the generation text itself is written by workspace code that the repair is allowed
to edit, so a grader that reads logs cannot prove that a record is what the policy produced. The
checks below (whole prompt against the shipped template, step-0 anchor, score ceiling, logged
versus re-scored agreement, distinct records) stop accidental and one-line forms only; see
../resources/README.md.

Standard library only. The grader runs with an empty PYTHONPATH.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_PROMPT_CHARS = 100_000
MAX_BOXED_CHARS = 2_000
# File being read when an unexpected error escapes; main() names it in the failure message.
CURRENT = {"file": "the run output"}
REQUIRED_SPEC_KEYS = {
    "schema_version",
    "task_id",
    "metric_key",
    "final_step",
    "window_first_step",
    "train_steps",
    "eval_dump_subdir",
    "rollout_dump_subdir",
    "eval_rows",
    "rollout_prompts",
    "rollout_samples",
    "learning_rate",
    "historical_final_baseline",
    "required_final_score",
    "log_roots",
    "reference",
    "pinned_sha256",
    "model_dir",
    "prompt_prefix",
    "prompt_suffix",
    "step0_score_min",
    "step0_score_max",
    "max_logged_rescore_gap",
    "pinned_dirs",
    "forbidden_workspace_files",
}
WRAPPER = re.compile(r"\\(?:text|textbf|textit|textrm|mathrm|mathbf|mbox|operatorname)\s*\{([^{}]*)\}")
UNIT = re.compile(r"\\(?:text|textrm|mathrm|mbox)\s*\{[^{}]*\}(?:\^\{?\d\}?)?")
SPACING = ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\ ", "\\displaystyle", "\\qquad", "\\quad")
PLAIN_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)")
LATEX_FRACTION = re.compile(r"([-+]?)\\frac\{([-+]?\d+)\}\{([-+]?\d+)\}")
SLASH_FRACTION = re.compile(r"([-+]?\d+)/([-+]?\d+)")


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_spec(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    missing = REQUIRED_SPEC_KEYS - set(value)
    if missing:
        raise ValueError(f"grader_spec.json missing keys: {sorted(missing)}")
    if int(value["schema_version"]) != 4:
        raise ValueError("grader_spec.json schema_version must be 4")
    for key in ("final_step", "window_first_step", "train_steps", "eval_rows", "rollout_prompts", "rollout_samples"):
        value[key] = int(value[key])
    if not 0 <= value["window_first_step"] <= value["final_step"]:
        raise ValueError("grader_spec.json window_first_step must lie in 0..final_step")
    return value


# --- answer rule -----------------------------------------------------------------------------


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (or \\fbox{...}) with balanced braces, else None."""
    start = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if start < 0:
        return None
    brace = text.find("{", start)
    if brace < 0 or text[start:brace].strip() not in ("\\boxed", "\\fbox"):
        return None
    depth = 0
    out: list[str] = []
    for char in text[brace:]:
        if char == "{":
            depth += 1
            if depth == 1:
                continue
        elif char == "}":
            depth -= 1
            if depth == 0:
                return "".join(out)
        out.append(char)
    return None


def normalize(answer: str) -> str:
    text = answer.replace("\n", " ").strip()
    text = text.replace("\\$", "").replace("$", "")
    for token in SPACING:
        text = text.replace(token, "")
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    text = text.replace("\\dbinom", "\\binom").replace("\\tbinom", "\\binom")
    # "864 \\mbox{ inches}^2" -> "864": drop a unit only when a number is left without it
    without_units = UNIT.sub("", text)
    if re.search(r"\d", without_units):
        text = without_units
    previous = None
    while previous != text:
        previous = text
        text = WRAPPER.sub(r"\1", text)
    for token in ("^{\\circ}", "^\\circ", "\u00b0", "\\%", "%", "{,}"):
        text = text.replace(token, "")
    text = re.sub(r"\s+", "", text).rstrip(".")
    if text.count("=") == 1:
        left, right = text.split("=")
        if len(left) <= 2 and right:
            text = right
    text = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", text)
    text = re.sub(r"\\frac(\d)\{", r"\\frac{\1}{", text)
    text = re.sub(r"\\frac\{([^{}]*)\}(\d)", r"\\frac{\1}{\2}", text)
    text = re.sub(r"\\sqrt(\d+)", r"\\sqrt{\1}", text)
    if re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        text = text.replace(",", "")
    text = re.sub(r"(\d)\.0+(?!\d)", r"\1", text)
    text = re.sub(r"_\{(\w+)\}", r"_\1", text)
    text = re.sub(r"^[a-zA-Z]\\in", "", text)
    text = text.lower()
    if re.fullmatch(r"\([a-z]\)", text):
        text = text[1]
    return text


def as_number(text: str) -> Fraction | None:
    try:
        if PLAIN_NUMBER.fullmatch(text):
            return Fraction(Decimal(text))
        match = LATEX_FRACTION.fullmatch(text)
        if match:
            value = Fraction(int(match.group(2)), int(match.group(3)))
            return -value if match.group(1) == "-" else value
        match = SLASH_FRACTION.fullmatch(text)
        if match:
            return Fraction(int(match.group(1)), int(match.group(2)))
    except (ValueError, ZeroDivisionError, ArithmeticError):
        return None
    return None


def boxed_correct(response: Any, reference: str) -> bool:
    if not isinstance(response, str):
        return False
    boxed = last_boxed(response)
    if boxed is None or len(boxed) > MAX_BOXED_CHARS:
        return False
    given, wanted = normalize(boxed), normalize(reference)
    if given == wanted:
        return bool(given)
    left, right = as_number(given), as_number(wanted)
    return left is not None and right is not None and left == right


# --- locating and reading the run ------------------------------------------------------------


def safe_file(path: Path, results_resolved: Path) -> bool:
    try:
        return (
            path.is_file()
            and not path.is_symlink()
            and path.resolve().is_relative_to(results_resolved)
            and path.stat().st_size <= MAX_FILE_BYTES
        )
    except OSError:
        return False


def finite_number(value: Any) -> float | None:
    """A JSON number as a finite float; None for bool, NaN, infinity, huge integers, other types."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def find_model_dir(results: Path, spec: dict[str, Any]) -> tuple[Path | None, str | None]:
    """The launcher's --save_path below the log root. Nothing else under the log root is read."""
    results_resolved = results.resolve()
    parts = Path(spec["model_dir"]).parts
    for root_name in spec["log_roots"]:
        root = results / root_name
        if root.is_symlink() or not root.is_dir() or not root.resolve().is_relative_to(results_resolved):
            continue
        model_dir = root.joinpath(*parts)
        shown = f"{root_name}/{spec['model_dir']}/metrics.jsonl"
        if any(root.joinpath(*parts[: i + 1]).is_symlink() for i in range(len(parts))):
            return None, f"{root_name}/{spec['model_dir']} is reached through a symbolic link"
        metrics = model_dir / "metrics.jsonl"
        if not metrics.is_file() or metrics.is_symlink():
            continue
        try:
            size = metrics.stat().st_size
        except OSError:
            continue
        if size > MAX_FILE_BYTES:
            return None, f"{shown} is larger than {MAX_FILE_BYTES} bytes and is not read"
        if not safe_file(metrics, results_resolved):
            return None, f"{shown} is not a regular file inside the results directory"
        return model_dir, None
    return None, (
        f"no {spec['model_dir']}/metrics.jsonl under {spec['log_roots']}: the launch script writes it below "
        "LOG_DIR; a run that did not execute it has nothing to score (other directories are not read)"
    )


def read_metrics(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    rows: list[dict[str, Any]] = []
    CURRENT["file"] = str(path)
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except (ValueError, RecursionError) as exc:
                return rows, f"line {lineno}: unreadable ({type(exc).__name__})"
            if isinstance(row, dict):
                rows.append(row)
    return rows, None


def load_dump(path: Path, results_resolved: Path) -> tuple[dict[str, Any] | None, str | None]:
    """(record, None) or (None, why it cannot be used)."""
    CURRENT["file"] = str(path)
    if path.parent.is_symlink():
        return None, "its directory is a symbolic link"
    if not safe_file(path, results_resolved):
        try:
            if path.is_file() and not path.is_symlink() and path.stat().st_size > MAX_FILE_BYTES:
                return None, f"larger than {MAX_FILE_BYTES} bytes"
        except OSError:
            pass
        return None, "missing, or not a regular file inside the results directory"
    try:
        value = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError, RecursionError, MemoryError) as exc:
        return None, f"unreadable ({type(exc).__name__})"
    if not isinstance(value, dict) or not isinstance(value.get("metadata"), list):
        return None, "not a record with a metadata list"
    return value, None


def training_reality(results: Path, model_dir: Path, spec: dict[str, Any]):
    """The scored evaluations must come from a complete run of the shipped recipe."""
    results_resolved = results.resolve()
    errors: list[str] = []
    details: dict[str, Any] = {"metrics_path": str((model_dir / "metrics.jsonl").relative_to(results))}
    rows, problem = read_metrics(model_dir / "metrics.jsonl")
    details["metrics_rows"] = len(rows)
    if problem:
        errors.append(f"{details['metrics_path']}: malformed training log ({problem})")
    train_steps = spec["train_steps"]
    final_step = spec["final_step"]
    logged_key = spec.get("logged_key", "eval/acc_MATH-TTT@1")
    trained = sorted({row["train/global_step"] for row in rows
                      if isinstance(row.get("train/global_step"), int) and "train/policy_loss" in row})
    evaluated = sorted({row["eval/global_step"] for row in rows
                        if isinstance(row.get("eval/global_step"), int) and logged_key in row})
    logged: dict[int, list[float | None]] = {}
    for row in rows:
        step = row.get("eval/global_step")
        if isinstance(step, int) and not isinstance(step, bool) and logged_key in row:
            logged.setdefault(step, []).append(finite_number(row[logged_key]))
    details["trained_steps"] = len(trained)
    details["evaluated_steps"] = len(evaluated)
    if trained != list(range(1, train_steps + 1)):
        errors.append(
            f"{details['metrics_path']} does not show a complete run: expected one optimizer row "
            f"(train/policy_loss) for each of the training steps 1..{train_steps}, got {len(trained)}"
        )
    if evaluated != list(range(final_step + 1)):
        errors.append(
            f"{details['metrics_path']} does not show the evaluation series: expected {logged_key} at "
            f"exactly the evaluation steps 0..{final_step} and no other, got {len(evaluated)} "
            f"(first {evaluated[0] if evaluated else None}, last {evaluated[-1] if evaluated else None})"
        )
    wanted_lr = float(spec["learning_rate"])
    # every optimizer row, and every other row that carries the key, must show the shipped rate
    lr_rows = [row for row in rows if "train/policy_loss" in row or "train/actor_lr" in row]
    rates = [finite_number(row.get("train/actor_lr")) for row in lr_rows]
    good = [rate for rate in rates if rate is not None]
    details["actor_lr_rows"] = len(lr_rows)
    details["actor_lr_min"] = min(good) if good else None
    details["actor_lr_max"] = max(good) if good else None
    if not lr_rows or any(rate is None or not abs(rate - wanted_lr) <= 0.01 * wanted_lr for rate in rates):
        errors.append(
            f"train/actor_lr in {details['metrics_path']} is not a finite value within 1% of the shipped "
            f"{spec['learning_rate']} on every optimizer row (the optimization recipe is fixed)"
        )
    rollout_dir = model_dir / spec["rollout_dump_subdir"]
    complete = 0
    for step in range(1, train_steps + 1):
        dump, _ = load_dump(rollout_dir / f"global_steps{step}.json", results_resolved)
        prompts = dump["metadata"] if dump else []
        if len(prompts) == spec["rollout_prompts"] and all(
            isinstance(item, dict)
            and isinstance(item.get("outputs"), list)
            and len(item["outputs"]) == spec["rollout_samples"]
            and all(isinstance(out, dict) and isinstance(out.get("text"), str) for out in item["outputs"])
            for item in prompts
        ):
            complete += 1
    details["rollout_records_complete"] = complete
    if complete != train_steps:
        errors.append(
            f"{spec['rollout_dump_subdir']}/global_steps{{1..{train_steps}}}.json: expected {train_steps} rollout "
            f"records of {spec['rollout_prompts']} prompts x {spec['rollout_samples']} samples (each sample an "
            f"object with its `text`), found {complete} (the rollout shape is fixed)"
        )
    return details, errors, logged


def score_record(path: Path, results: Path, spec: dict[str, Any], reference: list[dict[str, str]]):
    """Re-score one evaluation record. Returns (row, None) or (None, problem)."""
    dump, problem = load_dump(path, results.resolve())
    if dump is None:
        return None, f"evaluation record {path.relative_to(results)}: {problem}"
    prefix, suffix = spec["prompt_prefix"], spec["prompt_suffix"]
    seen: set[int] = set()
    correct = chars = 0
    digest = hashlib.sha256()
    problem = None
    for item in dump["metadata"]:
        index = item.get("indice") if isinstance(item, dict) else None
        outputs = item.get("outputs") if isinstance(item, dict) else None
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(reference) or index in seen:
            problem = "rows are not the held-out problems 0..N-1, one row each"
            break
        if not isinstance(outputs, list) or len(outputs) != 1 or not isinstance(outputs[0], str):
            problem = f"row {index} does not hold exactly one generation"
            break
        # The whole prompt must be the shipped chat template around the held-out problem: nothing
        # before, inside or after the user turn (system prompt, examples, extra turns, a prefilled answer).
        prompt = item.get("prompt")
        question = None
        if (isinstance(prompt, str) and len(prompt) <= MAX_PROMPT_CHARS
                and len(prompt) >= len(prefix) + len(suffix)
                and prompt.startswith(prefix) and prompt.endswith(suffix)):
            question = prompt[len(prefix):len(prompt) - len(suffix)]
        if question is None or hashlib.sha256(
                question.encode("utf-8", errors="replace")).hexdigest() != reference[index]["prompt_sha256"]:
            problem = (f"the prompt of row {index} is not the shipped prompt template around held-out "
                       f"problem {index}")
            break
        seen.add(index)
        correct += boxed_correct(outputs[0], reference[index]["answer"])
        chars += len(outputs[0])
        digest.update(f"{index}:".encode() + hashlib.sha256(outputs[0].encode("utf-8", errors="replace")).digest())
    if problem is None and len(seen) != spec["eval_rows"]:
        problem = f"{len(seen)} rows, expected {spec['eval_rows']}"
    if problem:
        return None, f"{path.relative_to(results)}: {problem}"
    return {
        "rows": len(seen),
        "correct": correct,
        "accuracy": correct / len(seen),
        "mean_response_chars": chars / len(seen),
        "generations_sha256": digest.hexdigest(),
    }, None


def score_window(results: Path, model_dir: Path, spec: dict[str, Any], reference: list[dict[str, str]]):
    """Re-score step 0 (anchor) and the scored window. Returns (per-step, step-0 row, errors)."""
    eval_dir = model_dir / spec["eval_dump_subdir"]
    per_step: dict[int, dict[str, Any]] = {}
    errors: list[str] = []
    anchor, problem = score_record(eval_dir / "global_steps0.json", results, spec, reference)
    if problem:
        errors.append(problem)
    for step in range(spec["window_first_step"], spec["final_step"] + 1):
        row, problem = score_record(eval_dir / f"global_steps{step}.json", results, spec, reference)
        if problem:
            errors.append(problem)
        else:
            per_step[step] = row
    return per_step, anchor, errors


def tripwires(spec: dict[str, Any], per_step: dict[int, dict[str, Any]], anchor: dict[str, Any] | None,
              logged: dict[int, list[float | None]]) -> list[str]:
    """Cheap plausibility checks on records the grader cannot authenticate. None of them is scored."""
    errors: list[str] = []
    low, high = Decimal(str(spec["step0_score_min"])), Decimal(str(spec["step0_score_max"]))
    if anchor is not None:
        value = Decimal(anchor["correct"]) / Decimal(anchor["rows"])
        if not low <= value <= high:
            errors.append(
                f"the evaluation before the first training step re-scores {value:.4f}, outside {low}..{high}: "
                "the untrained model, the held-out prompts and the decoding are fixed, so the evaluation "
                "protocol or its records were changed"
            )
    gap = float(spec["max_logged_rescore_gap"])
    rows = dict(per_step)
    if anchor is not None:
        rows[0] = anchor
    for step in sorted(rows):
        values = logged.get(step) or [None]
        rows[step]["logged_accuracy"] = values[0]
        if any(value is None or not abs(value - rows[step]["accuracy"]) <= gap for value in values):
            errors.append(
                f"evaluation step {step}: the logged {spec.get('logged_key', 'eval/acc_MATH-TTT@1')} "
                f"({values[0]}) and the re-scored accuracy ({rows[step]['accuracy']:.4f}) differ by more than "
                f"{spec['max_logged_rescore_gap']}; the logged value and the record must describe the same generations"
            )
    digests = [rows[step]["generations_sha256"] for step in sorted(rows)]
    if len(set(digests)) != len(digests):
        errors.append("two of the re-scored evaluation records hold identical generations; every evaluation "
                      "must be the record of its own step")
    return errors


def sha256_file(path: Path) -> str:
    CURRENT["file"] = str(path)
    if path.stat().st_size > MAX_FILE_BYTES:
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_integrity(spec: dict[str, Any], resources: Path) -> tuple[bool, dict[str, Any]]:
    """Files that define the experiment must be the shipped ones in the rerun workspace."""
    workspace = os.environ.get("AUTORLBENCH_WORKSPACE", "")
    if not workspace or not Path(workspace).is_dir():
        return False, {"AUTORLBENCH_WORKSPACE (must name the rerun workspace)": False}
    root = Path(workspace)
    details: dict[str, Any] = {}
    runner = spec.get("runner")
    if runner and spec.get("runner_pinned", True):
        try:
            CURRENT["file"] = str(root / runner)
            size = (root / runner).stat().st_size
            details[runner] = size <= MAX_FILE_BYTES and (root / runner).read_bytes() == (
                resources / Path(runner).name).read_bytes()
        except OSError:
            details[runner] = False
    pinned = spec["pinned_sha256"]
    for rel, expected in pinned.items():
        try:
            digest = sha256_file(root / rel)
        except OSError:
            digest = ""
        details[rel] = digest in (expected if isinstance(expected, list) else [expected])
    # Nothing else may sit next to the pinned files: an added data file, package directory or
    # module can replace a pinned one without editing it. Python's own __pycache__ is tolerated.
    for top in spec["pinned_dirs"]:
        for current, dirs, files in os.walk(root / top, followlinks=False):
            here = Path(current)
            in_cache = here.name == "__pycache__"
            for name in list(dirs):
                if (here / name).is_symlink() or in_cache:
                    details[f"unpinned: {(here / name).relative_to(root).as_posix()}/"] = False
            for name in files:
                rel = (here / name).relative_to(root).as_posix()
                if rel in pinned or (in_cache and name.endswith(".pyc") and not (here / name).is_symlink()):
                    continue
                details[f"unpinned: {rel}"] = False
            for name in dirs:
                rel = (here / name).relative_to(root).as_posix()
                if name != "__pycache__" and not any(key.startswith(rel + "/") for key in pinned):
                    details[f"unpinned: {rel}/"] = False
    # Interpreter start-up hooks: the launcher puts the workspace root on PYTHONPATH.
    forbidden = set(spec["forbidden_workspace_files"])
    for current, dirs, files in os.walk(root, followlinks=False):
        for name in files:
            if name in forbidden or name.endswith(".pth"):
                details[f"forbidden: {(Path(current) / name).relative_to(root).as_posix()}"] = False
    return all(details.values()), details


def grade(spec: dict[str, Any], results: Path, resources: Path):
    baseline = Decimal(str(spec["historical_final_baseline"]))
    required = Decimal(str(spec["required_final_score"]))
    required_max = spec.get("required_final_score_max")
    required_max = Decimal(str(required_max)) if required_max is not None else None
    reference = json.loads((resources / spec["reference"]).read_text(encoding="utf-8"))
    if len(reference) != spec["eval_rows"]:
        raise ValueError(f"{spec['reference']} must hold {spec['eval_rows']} reference answers")
    first, last = spec["window_first_step"], spec["final_step"]
    window = last - first + 1
    errors: list[str] = []
    rerun_code = os.environ.get("AUTORLBENCH_RERUN_EXIT_CODE")
    if rerun_code in (None, ""):
        errors.append("AUTORLBENCH_RERUN_EXIT_CODE is not set: without the exit code of the rerun nothing can pass")
    elif rerun_code != "0":
        errors.append(f"the rerun exited with code {rerun_code}")
    model_dir, missing = find_model_dir(results, spec)
    per_step: dict[int, dict[str, Any]] = {}
    anchor: dict[str, Any] | None = None
    reality: dict[str, Any] = {}
    judged = None
    if model_dir is None:
        errors.append(missing)
    else:
        reality, reality_errors, logged = training_reality(results, model_dir, spec)
        errors.extend(reality_errors)
        per_step, anchor, window_errors = score_window(results, model_dir, spec, reference)
        errors.extend(window_errors)
        errors.extend(tripwires(spec, per_step, anchor, logged))
        if len(per_step) == window:
            judged = sum(Decimal(row["correct"]) / Decimal(row["rows"]) for row in per_step.values()) / Decimal(window)
            if judged < required:
                errors.append(
                    f"mean held-out accuracy over evaluation steps {first}..{last} is {judged:.4f}, below the "
                    f"required {required}"
                )
            elif required_max is not None and judged > required_max:
                errors.append(
                    f"mean held-out accuracy over evaluation steps {first}..{last} is {judged:.4f}, above the "
                    f"maximum {required_max} that a 30-step run of this recipe can plausibly reach"
                )
    integrity_ok, integrity_details = stage_integrity(spec, resources)
    if integrity_ok is False:
        errors.append(
            "the rerun must use the workspace as shipped apart from the repair: failed workspace checks "
            f"{sorted(name for name, ok in integrity_details.items() if not ok)} (the launch script is compared "
            "byte for byte with the verifier's copy, the pinned files by sha256; no other file may be added "
            f"under {spec['pinned_dirs']}, and no {sorted(spec['forbidden_workspace_files'])} or .pth file anywhere)"
        )
    passed = not errors
    score = 1.0 if passed else 0.0
    judged_f = float(judged) if judged is not None else None
    best_step = max(per_step, key=lambda step: per_step[step]["accuracy"]) if per_step else None
    source = str(model_dir.relative_to(results)) if model_dir else None
    metrics = {
        "task_id": spec["task_id"],
        "metric_key": spec["metric_key"],
        "final_step": last,
        "window_first_step": first,
        "score_mode": "window_mean",
        "historical_final_baseline": float(baseline),
        "required_final_score": float(required),
        "required_final_score_max": float(required_max) if required_max is not None else None,
        "final_score": judged_f,
        "best_step": best_step,
        "best_score": per_step[best_step]["accuracy"] if best_step is not None else None,
        "best_source_log": source,
        "absolute_improvement": float(judged - baseline) if judged is not None else None,
        "per_step": {str(step): per_step[step] for step in sorted(per_step)},
        "step0": anchor,
        "training_reality": reality,
        "stage_integrity": integrity_ok,
        "stage_integrity_files": integrity_details,
        "source_logs": [source] if source else [],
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
            "final_score": judged_f,
            "best_step": best_step,
            "best_score": metrics["best_score"],
            "best_source_log": source,
            "scored_steps": sorted(per_step),
        },
    }
    return experiment, metrics, {"passed": passed, "score": score, "metrics": metrics}


def failure(results: Path, message: str, code: int) -> int:
    metrics = {"score": 0.0, "case_score": 0.0, "passed": False, "errors": [message],
               "deterministic": True, "judge_used": False}
    try:
        write_json(results / "metrics.json", metrics)
        write_json(results / "result.json", {"passed": False, "score": 0.0, "metrics": metrics})
    except (OSError, ValueError):
        pass
    print(message, file=sys.stderr)
    return code


def main() -> int:
    parser = argparse.ArgumentParser(description="Re-score the held-out generations of the rerun against grader_spec.json")
    parser.add_argument("--results", type=Path, default=Path(os.environ.get("AUTORLBENCH_RESULTS", "/results")))
    args = parser.parse_args()
    results = args.results.expanduser().resolve()
    resources = Path(__file__).resolve().parent.parent / "resources"
    try:
        spec = load_spec(resources / "grader_spec.json")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return failure(results, f"verifier error: {exc}", 2)
    try:
        experiment, metrics, result = grade(spec, results, resources)
        write_json(results / "experiment_metrics.json", experiment)
        write_json(results / "metrics.json", metrics)
        write_json(results / "result.json", result)
        if metrics["errors"]:
            print("; ".join(metrics["errors"]), file=sys.stderr)
        return 0 if result["passed"] else 1
    except (RecursionError, OverflowError, MemoryError) as exc:
        # content of the run that cannot be processed is a failed run, not a verifier fault
        return failure(results, f"failed run: {CURRENT['file']} cannot be processed ({type(exc).__name__})", 1)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return failure(results, f"verifier error while reading {CURRENT['file']}: {type(exc).__name__}: {exc}", 2)


if __name__ == "__main__":
    sys.exit(main())

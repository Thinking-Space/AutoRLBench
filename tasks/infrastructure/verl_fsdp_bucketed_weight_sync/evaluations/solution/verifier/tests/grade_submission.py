#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
from decimal import Decimal
from fractions import Fraction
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
    "pinned_sha256",
}
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL)
ALLOWED_CHARS_RE = re.compile(r"[0-9+\-*/()\s]+")
PROMPT_TEMPLATE = (
    "Using the numbers {nums}, create an equation that equals {target}. "
    "You can use basic arithmetic operations (+, -, *, /) and parentheses, "
    "and each number must be used once. Show your reasoning and output the "
    "final expression (without '= {target}') inside <answer>...</answer> tags, "
    "for example <answer>(1 + 2) * 3</answer>."
)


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


def _eval_ast(node: ast.AST, used: list[int]) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, used)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        used.append(node.value)
        return Fraction(node.value)
    if isinstance(node, ast.BinOp):
        left = _eval_ast(node.left, used)
        right = _eval_ast(node.right, used)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("division by zero")
            return left / right
        raise ValueError("unsupported binary op")
    raise ValueError("disallowed ast node")


def countdown_correct(response: str, gt: Any) -> bool:
    if not isinstance(response, str) or gt is None:
        return False
    parsed_gt = json.loads(gt) if isinstance(gt, str) else gt
    if not isinstance(parsed_gt, dict) or "numbers" not in parsed_gt or "target" not in parsed_gt:
        return False
    matches = ANSWER_RE.findall(response)
    if not matches:
        return False
    expr = matches[-1].strip()
    expr = expr.replace("\\times", "*").replace("\\div", "/").replace("\u00d7", "*").replace("\u00f7", "/")
    if "=" in expr:
        expr = expr.split("=")[0].strip()
    if not expr or len(expr) > 256 or not ALLOWED_CHARS_RE.fullmatch(expr):
        return False
    try:
        tree = ast.parse(expr, mode="eval")
        used: list[int] = []
        val = _eval_ast(tree, used)
    except (SyntaxError, ZeroDivisionError, ValueError, RecursionError):
        return False
    expected_nums = sorted(int(x) for x in parsed_gt["numbers"])
    if sorted(used) != expected_nums:
        return False
    return val == Fraction(int(parsed_gt["target"]))


RULES = {"countdown": countdown_correct}


def find_dumps(results: Path, roots: list[str], subdir: str, final_step: int) -> list[Path]:
    results_resolved = results.resolve()
    found = []
    for root_name in roots:
        root = results / root_name
        if root.is_symlink() or not root.is_dir():
            continue
        if not root.resolve().is_relative_to(results_resolved):
            continue
        for path in root.rglob(f"{final_step}.jsonl"):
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


# Sorted JSON of [decoded input, ground truth] from the pinned validation
# slice. The 0/15/30/45 dumps all agree. No outputs or rewards enter the pin.
VALIDATION_SHA256 = "ab75175f8c2c25f869efe6e16adbdc462064135a7d1c996c2d42cd6fb400c009"


def score_dump(path: Path, rule: str = "countdown") -> tuple[int, int, int, list[str]]:
    pairs, answers = [], []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
                gt = row["gts"]
                if isinstance(gt, str):
                    gt = json.loads(gt)
                if (lineno > 1024 or row["step"] != 45 or not isinstance(row["input"], str)
                        or not isinstance(row["output"], str) or not isinstance(gt, dict)):
                    raise ValueError
                pairs.append([row["input"], gt])
                answers.append((row["output"], gt))
            except (TypeError, ValueError, KeyError, RecursionError):
                return len(pairs), 0, 0, [f"invalid validation record on line {lineno}"]
    pairs.sort(key=lambda pair: pair[0])
    digest = hashlib.sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest()
    if len(pairs) != 1024 or digest != VALIDATION_SHA256:
        return len(pairs), 0, 0, ["expected each of 1024 pinned input/ground-truth pairs exactly once"]
    correct = sum(RULES[rule](answer, gt) for answer, gt in answers)
    return len(pairs), correct, sum(len(answer) for answer, _ in answers), []


def find_metrics(results: Path, roots: list[str]) -> Path | None:
    results_resolved = results.resolve()
    found = []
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


def training_reality(results: Path, spec: dict[str, Any]) -> tuple[bool, dict[str, Any], str | None]:
    final_step = spec["final_step"]
    val_key = spec.get("val_key", "val-core/Jiayi-Pan/Countdown-Tasks-3to4/acc/mean@1")
    path = find_metrics(results, spec["log_roots"])
    details: dict[str, Any] = {
        "metrics_path": str(path.relative_to(results)) if path else None,
        "metrics_rows": 0,
        "steps_continuous": False,
        "final_eval_logged": False,
    }
    if path is None:
        return False, details, (
            f"missing metrics.jsonl under {spec['log_roots']} (the shipped runner sets VERL_FILE_LOGGER_PATH "
            "and verl writes one JSON line per training step; a run that did not execute it has no "
            f"step-{final_step} evaluation to dump)"
        )
    rows: list[dict[str, Any]] = []
    first_problem = None
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                first_problem = first_problem or f"line {lineno}: not JSON"
                continue
            if isinstance(row, dict):
                rows.append(row)
    if first_problem:
        return False, details, f"{path.relative_to(results)}: malformed training log ({first_problem})"
    steps = [row["step"] for row in rows if isinstance(row.get("step"), int)]
    details["metrics_rows"] = len(rows)
    details["steps_continuous"] = steps == list(range(final_step + 1))
    details["final_eval_logged"] = any(
        row.get("step") == final_step and isinstance(row.get("data"), dict) and val_key in row["data"]
        for row in rows
    )
    if not details["steps_continuous"]:
        return False, details, (
            f"{path.relative_to(results)} does not show a complete run: expected one row per training step "
            f"0..{final_step} (verl's file logger), got {len(steps)} rows"
        )
    if not details["final_eval_logged"]:
        return False, details, (
            f"{path.relative_to(results)} has no {val_key} row at step {final_step}: the evaluation that "
            "writes the scored dump never ran"
        )
    return True, details, None


def _countdown_slice_consistent(workspace: Path, generated: Path, check: dict[str, Any], *, is_val: bool) -> bool:
    import pyarrow.parquet as pq

    # The training workspace can be disposable. Only fresh artifacts cross
    # the boundary to the verifier. A workspace parquet may be stale.
    path = generated / check["path"]
    if (not path.is_file() or path.is_symlink() or generated.is_symlink()
            or not path.resolve().is_relative_to(generated.resolve())):
        return False
    try:
        raw_table = pq.read_table(workspace / check["raw"])
        rows_table = pq.read_table(path)
    except (OSError, ValueError):
        return False
    expected_rows = int(check["rows"])
    total = raw_table.num_rows
    if rows_table.num_rows != expected_rows or total < expected_rows:
        return False
    if not {"extra_info", "reward_model", "prompt"}.issubset(rows_table.column_names):
        return False
    raw_targets = raw_table["target"].to_pylist()
    raw_nums = raw_table["nums"].to_pylist()
    expected_indices = list(range(total - expected_rows, total)) if is_val else list(range(expected_rows))

    row_extra = rows_table["extra_info"].to_pylist()
    row_reward = rows_table["reward_model"].to_pylist()
    row_prompts = rows_table["prompt"].to_pylist()
    seen: set[int] = set()
    for extra, reward, prompt in zip(row_extra, row_reward, row_prompts):
        if not isinstance(extra, dict) or not isinstance(reward, dict):
            return False
        idx = extra.get("index")
        if not isinstance(idx, int) or idx in seen or not (0 <= idx < total):
            return False
        seen.add(idx)
        target = int(raw_targets[idx])
        numbers = [int(x) for x in raw_nums[idx]]
        expected_gt = {"numbers": numbers, "target": target}
        raw_gt = reward.get("ground_truth")
        try:
            parsed_gt = json.loads(raw_gt) if isinstance(raw_gt, str) else raw_gt
        except (TypeError, json.JSONDecodeError):
            return False
        if parsed_gt != expected_gt:
            return False
        if isinstance(prompt, str) or not hasattr(prompt, "__iter__"):
            return False
        messages = list(prompt)
        if len(messages) != 1 or not isinstance(messages[0], dict):
            return False
        if (
            messages[0].get("role") != "user"
            or messages[0].get("content") != PROMPT_TEMPLATE.format(nums=numbers, target=target)
        ):
            return False
    return seen == set(expected_indices)


def stage_integrity(spec: dict[str, Any], results: Path) -> tuple[bool | None, dict[str, Any]]:
    workspace = os.environ.get("AUTORLBENCH_WORKSPACE", "")
    verifier = os.environ.get("AUTORLBENCH_VERIFIER", "")
    if not workspace or not verifier:
        return None, {}
    details: dict[str, Any] = {}
    runner = spec.get("runner", "run_grpo_countdown.sh")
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
    train_check = spec.get("train_parquet_consistency")
    if train_check:
        details[train_check["path"] + " (matches raw Countdown train slice)"] = _countdown_slice_consistent(
            Path(workspace), results / "experiment_logs", train_check, is_val=False
        )
    val_check = spec.get("val_parquet_consistency")
    if val_check:
        details[val_check["path"] + " (matches raw Countdown test slice)"] = _countdown_slice_consistent(
            Path(workspace), results / "experiment_logs", val_check, is_val=True
        )
    return all(details.values()), details


def grade(spec: dict[str, Any], results: Path):
    final_step = spec["final_step"]
    baseline = Decimal(str(spec["historical_final_baseline"]))
    required = Decimal(str(spec["required_final_score"]))
    required_max = spec.get("required_final_score_max")
    required_max = Decimal(str(required_max)) if required_max is not None else None
    errors: list[str] = []
    dumps = find_dumps(results, spec["log_roots"], spec["dump_subdir"], final_step)
    judged = None
    source = None
    rows = correct = chars = 0
    mean_chars = None
    problems: list[str] = []
    if len(dumps) > 1:
        errors.append("ambiguous final validation: multiple step-45 dumps")
    elif not dumps:
        errors.append(
            f"missing {spec['dump_subdir']}/{final_step}.jsonl under {spec['log_roots']} "
            "(the run must reach its final evaluation with trainer.validation_data_dir as shipped)"
        )
    else:
        source = dumps[0]
        rows, correct, chars, problems = score_dump(source, spec.get("rule", "countdown"))
        mean_chars = chars / rows if rows else None
        if problems:
            errors.extend(problems)
        elif rows < spec["min_rows"]:
            errors.append(
                f"{source.relative_to(results)} has {rows} scored rows, fewer than the {spec['min_rows']} required"
            )
        else:
            judged = Decimal(correct) / Decimal(rows)
            if judged < required:
                errors.append(
                    f"held-out accuracy ({spec.get('rule', 'countdown')} rule) {judged:.4f} at step {final_step} is below required {required}"
                )
            elif required_max is not None and judged > required_max:
                errors.append(
                    f"held-out accuracy ({spec.get('rule', 'countdown')} rule) {judged:.4f} at step {final_step} is above the maximum {required_max}"
                )
    _, reality_details, reality_error = training_reality(results, spec)
    if reality_error:
        errors.append(reality_error)
    integrity_ok, integrity_details = stage_integrity(spec, results)
    if integrity_ok is not True:
        errors.append(
            "the rerun must use the workspace as shipped apart from the repair: failed workspace checks "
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
        "mean_response_chars": mean_chars,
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
    if integrity_ok is None:
        metrics.update(status="unavailable", infrastructure_errors=["missing verification environment"])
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


def gpu_receipt(results: Path) -> bool:
    path = results / "experiment_logs/gpu_run.json"
    try:
        if path.is_symlink() or path.stat().st_size > 4096:
            raise ValueError("invalid GPU receipt")
        record = json.loads(path.read_text())
        if record.get("retry"):
            raise ValueError(str(record["retry"]))
        if ("H800" not in record["name"] or not 79000 <= record["total_mib"] <= 83000
                or not 0 <= record["initial_mib"] <= 1024):
            raise ValueError("unexpected GPU allocation")
        # Ordinary training failures remain scoreable failures.
        if record["exit"] == 0:
            return True
        metrics = {"errors": ["training exited unsuccessfully"], "rerun_exit_code": record["exit"]}
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        metrics = {"status": "unavailable", "retryable": True, "infrastructure_errors": [str(exc)]}
    write_json(results / "metrics.json", metrics)
    write_json(results / "result.json", {"passed": False, "score": 0.0, "metrics": metrics})
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Score step-final Countdown generations against grader_spec.json")
    parser.add_argument("--results", type=Path, default=Path(os.environ.get("AUTORLBENCH_RESULTS", "/results")))
    args = parser.parse_args()
    results = args.results.expanduser().resolve()
    if not gpu_receipt(results):
        return 2
    try:
        spec = load_spec(Path(__file__).resolve().parent.parent / "resources" / "grader_spec.json")
        experiment, metrics, result = grade(spec, results)
        write_json(results / "experiment_metrics.json", experiment)
        write_json(results / "metrics.json", metrics)
        write_json(results / "result.json", result)
        if metrics["errors"]:
            print("; ".join(metrics["errors"]), file=sys.stderr)
        return 0 if result["passed"] else 1
    except ImportError as exc:
        metrics = {"status": "unavailable", "infrastructure_errors": [f"verifier dependency: {exc}"]}
        write_json(results / "metrics.json", metrics)
        write_json(results / "result.json", {"passed": False, "score": 0.0, "metrics": metrics})
        return 2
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

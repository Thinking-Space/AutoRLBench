from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

from .runtime_inputs import PRIVATE_NAMES, is_private_runtime_artifact

from ..core.types import (
    EvaluationPaths,
    IMAGE_REFERENCE_RE,
    TaskPaths,
    ValidationReport,
)

# The six task categories, one per directory under tasks/. `type` holds the category
# (the README table's `Type` row); `domain` is the scenario (the `Domain` row),
# so the two must not be confused. `domain` is deliberately free-form — the benchmark
# keeps adding new scenarios, so no fixed vocabulary is enforced or recommended here.
TASK_TYPES = (
    "algorithm",
    "configuration",
    "reward",
    "data",
    "environment",
    "infrastructure",
)


def validate_task_paths(paths: TaskPaths, strict: bool = True) -> ValidationReport:
    """Check the task's directories and entry files."""
    report = ValidationReport()
    _expect_file(report, paths.task_toml, "task.toml")
    _expect_dir(report, paths.workspace, "workspace")
    # environment/ now holds only optional content (prepare.sh etc.); the image itself comes from
    # the digest-pinned metadata environment.image (one of the shared images in ENVIRONMENTS.md).
    if paths.environment.exists() and not paths.environment.is_dir():
        report.add("error", "environment", "expected a directory")
    if not paths.evaluations:
        report.add("error", "evaluations", "at least one evaluation is required")
    for evaluation in paths.evaluations.values():
        _validate_evaluation_paths(
            report,
            evaluation,
            strict=strict,
            legacy=evaluation.root == paths.root,
        )
    _validate_isolation_inputs(report, paths)
    return report


def _validate_isolation_inputs(report: ValidationReport, paths: TaskPaths) -> None:
    """Reject known answer-bearing artifacts before any backend stages a task.

    This is a regression guard, not a substitute for reviewing task content or
    enforcing container isolation. Filenames alone cannot recognize every oracle.
    """
    for root in (paths.workspace, paths.environment):
        if root.is_symlink():
            report.add("error", str(root.relative_to(paths.root)), "stage input roots must be real directories")
            continue
        if not root.is_dir():
            continue
        for directory, dirs, files in os.walk(root):
            for name in dirs + files:
                path = Path(directory) / name
                relative = str(path.relative_to(paths.root))
                if path.is_symlink():
                    try:
                        path.resolve().relative_to(root.resolve())
                    except (ValueError, RuntimeError):
                        report.add("error", relative, "symlink escapes its stage input tree")
                if name == ".git":
                    report.add("error", relative, "Git history must not be shipped as a runtime input")
                elif root == paths.workspace and is_private_runtime_artifact(path):
                    report.add("error", relative, "move raw W&B evidence into verifier provenance; remove cached bytecode")
                if name in PRIVATE_NAMES:
                    report.add("error", relative, "move author metadata into evaluations/issue/verifier/provenance/ or private prepare resources")
            dirs[:] = [name for name in dirs if name != ".git"]
    if (paths.environment / "private").exists():
        report.add("error", "environment/private", "reserved for staged verifier/prepare resources; do not ship here")
    prepare = paths.environment / "prepare.sh"
    if prepare.is_file():
        for line in prepare.read_text(encoding="utf-8").splitlines():
            if line.lstrip().startswith("#") and paths.root.name in line:
                report.add("error", "environment/prepare.sh", "prepare comments must not reveal the task id")
                break


def _validate_evaluation_paths(
    report: ValidationReport,
    evaluation: EvaluationPaths,
    *,
    strict: bool,
    legacy: bool,
) -> None:
    prefix = "" if legacy else f"evaluations/{evaluation.level}/"
    if not legacy:
        _expect_dir(report, evaluation.root, prefix.rstrip("/"))
    _expect_file(report, evaluation.instruction_md, f"{prefix}instruction.md")
    if evaluation.level == "issue":
        _expect_file(report, evaluation.oracle, f"{prefix}oracle.md")
        _expect_file(report, evaluation.ground_truth, f"{prefix}ground_truth.json")
        if evaluation.ground_truth.is_file():
            from ..issue_eval.schema import load_ground_truth
            try:
                load_ground_truth(evaluation.ground_truth, evaluation.root.parent.parent.name)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                report.add("error", f"{prefix}ground_truth.json", str(exc))
    else:
        _expect_dir(report, evaluation.oracle, f"{prefix}oracle")
    _expect_dir(report, evaluation.verifier, f"{prefix}verifier")
    _expect_file(report, evaluation.verifier_test, f"{prefix}verifier/test.sh")
    if strict:
        _expect_optional_dir(
            report,
            evaluation.verifier_tests,
            f"{prefix}verifier/tests",
        )
        _expect_optional_dir(
            report,
            evaluation.verifier_resources,
            f"{prefix}verifier/resources",
        )


def validate_metadata(
    metadata: Dict[str, Any], paths: Optional[TaskPaths] = None
) -> ValidationReport:
    """Check the fields the current schema requires in metadata.

    `paths` is optional: if given, also check that metadata paths into the task directory exist
    (currently only `training.script`). Without it this still works; the function only needs metadata.
    """
    report = ValidationReport()
    required_fields = [
        "title",
        "submitter",
        "license",
        "created_date",
        "type",
        "domain",
        "model",
        "dataset",
        "training",
        "environment",
        "outcome",
    ]
    for key in required_fields:
        if key not in metadata or metadata[key] in (None, ""):
            report.add("error", f"metadata.{key}", "missing required field")

    task_type = metadata.get("type")
    if task_type not in (None, "") and task_type not in TASK_TYPES:
        report.add(
            "error",
            "metadata.type",
            f"expected one of {TASK_TYPES}, got {task_type!r}",
        )
    domain = metadata.get("domain")
    if domain in TASK_TYPES:
        # `domain` used to hold the category. A value from that set means the file was
        # never migrated: the category belongs in `type`, and `domain` is the scenario
        # (e.g. Math) shown in the README table's Domain row.
        report.add(
            "error",
            "metadata.domain",
            f"unexpected category {domain!r}: metadata.domain is the scenario "
            "(e.g. Math); the category belongs in metadata.type",
        )
    elif paths is not None and task_type in TASK_TYPES and paths.root.parent.name != task_type:
        # The category is also the directory the task lives in; a mismatch means the
        # task was moved or the type was mistyped. A warning, because the loader is
        # also used on synthetic layouts (tests) whose parents are not category dirs.
        report.add(
            "warning",
            "metadata.type",
            f"{task_type!r} does not match the task's category directory "
            f"{paths.root.parent.name!r}",
        )

    for key in ("submitter", "model", "dataset", "training", "environment", "outcome"):
        _expect_mapping(report, metadata.get(key), f"metadata.{key}")

    submitter = metadata.get("submitter") or {}
    if isinstance(submitter, dict):
        _expect_nonempty(report, submitter.get("name"), "metadata.submitter.name")

    model = metadata.get("model") or {}
    if isinstance(model, dict):
        _expect_nonempty(report, model.get("name"), "metadata.model.name")

    dataset = metadata.get("dataset") or {}
    if isinstance(dataset, dict):
        _expect_nonempty(report, dataset.get("name"), "metadata.dataset.name")

    training = metadata.get("training") or {}
    if isinstance(training, dict):
        for key in ("framework", "algo"):
            _expect_nonempty(report, training.get(key), f"metadata.training.{key}")
        _validate_training(report, training, paths)

    environment = metadata.get("environment") or {}
    if isinstance(environment, dict):
        _validate_environment(report, environment)

    outcome = metadata.get("outcome") or {}
    if isinstance(outcome, dict):
        for key in ("failure_type", "failure_reason"):
            _expect_nonempty(report, outcome.get(key), f"metadata.outcome.{key}")
    return report


def dump_report(report: ValidationReport) -> str:
    """Convert the validation result to JSON the CLI can print directly."""
    return json.dumps(report.to_dict(), indent=2, ensure_ascii=False)


def _expect_file(
    report: ValidationReport, path, label: str, required: bool = True
) -> None:
    if not path.exists():
        report.add("error" if required else "warning", label, "missing file")
    elif not path.is_file():
        report.add("error", label, "expected a file")


def _expect_dir(
    report: ValidationReport, path, label: str, required: bool = True
) -> None:
    if not path.exists():
        report.add("error" if required else "warning", label, "missing directory")
    elif not path.is_dir():
        report.add("error", label, "expected a directory")


def _expect_optional_dir(report: ValidationReport, path, label: str) -> None:
    if path.exists() and not path.is_dir():
        report.add("error", label, "expected a directory")


def _validate_training(
    report: ValidationReport, training: Dict[str, Any], paths: Optional[TaskPaths]
) -> None:
    """Validate the launch script in the training section.

    `script` is the single source of truth for "how this task runs": the task card and
    instruction.md point the agent at the same path. Guessing via glob (*_rl.sh / run_*.sh
    under examples) missed tasks like rlve that keep scripts under scripts/training/,
    so tasks now declare it themselves.

    The path is relative to workspace/, not the task root: in the container workspace is mounted
    at /workspace, the training script runs there, and the task card should record the same path.

    Not required: `framework: none` tasks (e.g. pure code fixes) have no training script.
    But declaring a framework without a script is an omission and gets a warning.
    """
    script = training.get("script")
    args = training.get("script_args")

    if script in (None, ""):
        framework = str(training.get("framework") or "").strip().lower()
        if framework not in ("", "none"):
            report.add(
                "warning",
                "metadata.training.script",
                "missing: declare the launch script (relative to workspace/) so "
                "that the task card records how the task is run",
            )
        if args not in (None, ""):
            report.add(
                "error",
                "metadata.training.script_args",
                "cannot be set without metadata.training.script",
            )
        return

    if not isinstance(script, str):
        report.add(
            "error",
            "metadata.training.script",
            f"expected a path relative to workspace/, got {script!r}",
        )
    elif script.startswith("/") or ".." in Path(script).parts:
        # An absolute path means nothing on another machine, and `..` points outside workspace;
        # in the container only workspace belongs to the task.
        report.add(
            "error",
            "metadata.training.script",
            f"must stay inside workspace/: {script}",
        )
    elif paths is not None and not (paths.workspace / script).is_file():
        # A wrong path and a missing one fail very differently: the former only blows up at `run`,
        # which is often hours later.
        report.add(
            "error",
            "metadata.training.script",
            f"workspace/{script} does not exist",
        )

    if args in (None, ""):
        return
    if not isinstance(args, list):
        # A single string "a b c" and three arguments differ once arguments contain spaces; accept
        # only a list so readers need not guess who does the splitting.
        report.add(
            "error",
            "metadata.training.script_args",
            "expected a list of strings, one argument per item",
        )
        return
    for index, arg in enumerate(args):
        if not isinstance(arg, str):
            # In TOML `0` is an int; `"0"` is what the argument actually looks like.
            report.add(
                "error",
                f"metadata.training.script_args[{index}]",
                "expected a string; quote the value in task.toml",
            )


def _validate_environment(report: ValidationReport, environment: Dict[str, Any]) -> None:
    """Validate the environment section: `image` is required, `image_stack` / `prepare` / `env` / `gpus` optional.

    `image` is the pullable image reference (repo[:tag][@sha256:<digest>]) the backends pull; it must be
    pinned by digest — a tag alone floats, and the packaged image is this benchmark's ground truth.
    `image_stack` optionally describes the stack inside that image; it is free-form and not checked
    against anything. Old-schema `conda` / `dockerfile` / `requirements` are errors rather than ignored:
    if ignored, task authors would think they still have an effect.
    """
    for legacy in ("conda", "dockerfile", "requirements"):
        if legacy in environment:
            report.add(
                "error",
                f"metadata.environment.{legacy}",
                "no longer supported; declare the pullable reference with "
                "environment.image (and optionally describe the stack with "
                "environment.image_stack)",
            )

    image = environment.get("image")
    if image in (None, ""):
        report.add("error", "metadata.environment.image", "missing required value")
    elif not isinstance(image, str):
        report.add("error", "metadata.environment.image", f"expected a string, got {image!r}")
    elif not IMAGE_REFERENCE_RE.match(image):
        report.add(
            "error",
            "metadata.environment.image",
            f"must be a pullable image reference repo[:tag][@sha256:<digest>], got {image!r}",
        )
    elif not re.search(r"@sha256:[0-9a-f]{64}$", image):
        report.add(
            "error",
            "metadata.environment.image",
            "not pinned by digest; build and push the packaged image, then pin it "
            "as repo:tag@sha256:<digest>",
        )

    image_stack = environment.get("image_stack")
    if image_stack not in (None, "") and not isinstance(image_stack, str):
        report.add(
            "error",
            "metadata.environment.image_stack",
            f"expected a string, got {image_stack!r}",
        )

    prepare = environment.get("prepare")
    if prepare not in (None, "") and not isinstance(prepare, str):
        report.add(
            "error",
            "metadata.environment.prepare",
            "expected a path relative to the task root",
        )

    env = environment.get("env")
    if env not in (None, ""):
        if not isinstance(env, dict):
            report.add("error", "metadata.environment.env", "expected a mapping")
        else:
            for key, value in env.items():
                if str(key).startswith("AUTORLBENCH_"):
                    # These are the harness's own channels; letting a task override them lets it rewrite the evaluation's judgment of itself.
                    report.add(
                        "error",
                        f"metadata.environment.env.{key}",
                        "tasks must not set AUTORLBENCH_* variables",
                    )
                elif not isinstance(value, str):
                    # In TOML `CUDA_VISIBLE_DEVICES = 0` is an int; it must be written as `"0"`.
                    report.add(
                        "error",
                        f"metadata.environment.env.{key}",
                        "expected a string; quote the value in task.toml",
                    )

    gpus = environment.get("gpus")
    if gpus is not None and (isinstance(gpus, bool) or not isinstance(gpus, int)):
        report.add(
            "error",
            "metadata.environment.gpus",
            f"expected an integer GPU count, got {gpus!r}",
        )
    elif isinstance(gpus, int) and not isinstance(gpus, bool) and gpus < 0:
        report.add("error", "metadata.environment.gpus", "must not be negative")


def _expect_mapping(report: ValidationReport, value: Any, label: str) -> None:
    if not isinstance(value, dict):
        report.add("error", label, "expected a mapping")


def _expect_nonempty(report: ValidationReport, value: Any, label: str) -> None:
    if value in (None, "", [], {}):
        report.add("error", label, "missing required value")

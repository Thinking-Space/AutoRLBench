from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from ..core.harbor_types import (
    HarborEvaluationConfig,
    HarborEvaluationReport,
    HarborRun,
    HarborTaskUnit,
    PreparedHarborTask,
    harbor_run_label,
)
from ..core.types import (
    DATASETS_DIR,
    MODELS_DIR,
    PREPARED_DIR,
    CommandResult,
    EvaluationConfig,
    EvaluationPaths,
    EvaluationResult,
    TaskPackage,
)
from ..tasks import SchemaError
from ..tasks import runtime_inputs
from ..runtimes.base import AUTORLBENCH_ACTIVATE_BODY, OFFLINE_ENV
from ..runtimes import agent_isolation
from ..runtimes.providers.docker import DEFAULT_SHM_SIZE
from .evaluator import (
    TaskEvaluator,
    load_valid_package,
    required_environment_image,
    select_evaluation,
    validate_staging_parent,
)
from .run_log import HarborRunLog
from .network_policy import validate_agent_network_args
from .harbor_agent import guarded_agent_args
from .harbor_environment import guarded_environment_args
from .run_spec import (
    REPORT_FILENAME,
    RunSpec,
    RunSpecError,
    load_run_spec,
)
from ..utils.filesystem import copy_tree, ensure_dir, link_tree, tree_digest, untrusted_tree_digest, read_untrusted_file, write_artifact_text, write_text


# Location of the activate hook. It used to be baked into the image's /etc/profile.d; nothing is
# baked into images anymore, so the content is defined in one place, runtimes.base's
# AUTORLBENCH_ACTIVATE_BODY, and the prepare stage writes it into the prepared directory (see
# HarborPreparer.prepare), where the container picks it up via the PREPARED_DIR mount. Harbor runs
# commands with a non-login `bash -c`, so BASH_ENV pointing here is what makes it load.
ACTIVATE_HOOK = f"{PREPARED_DIR}/autorlbench-activate.sh"


def _agent_isolation_command() -> str:
    # Inline the trusted host copy: the workspace is agent-writable and may not
    # supply the code that determines whether its own sandbox is safe to start.
    source = Path(agent_isolation.__file__).read_text(encoding="utf-8")
    return "python3 -I -c " + shlex.quote(source)


def _render_compose_overlay(gpus: int) -> str:
    """Render the compose overlay to hang on Harbor's `main` service.

    This replaces the per-task environment/docker-compose.yaml files: their contents were all the
    same apart from the card count -- reserve `gpus` devices for the container and raise /dev/shm
    from docker's default 64MB to DEFAULT_SHM_SIZE (verl/ray workers and NCCL both buffer in
    /dev/shm; the default dies on the first rollout with an unreadable bus error). The shm_size
    matches the docker backend's `--shm-size`, the same constant.

    `working_dir` exists for a different reason: the generated task.toml declares workdir
    "/workspace", which Harbor only uses as the `-w` cwd of its `compose exec` calls -- it does not
    write it into the service definition, and /workspace itself only appears when Harbor uploads
    environment/ *after* the container starts. Harbor's first exec (ensure_dirs, creating
    /logs/{agent,verifier,artifacts}) therefore runs `exec -w /workspace` against a directory that
    does not exist yet, fails with "chdir ... no such file or directory" (an error ensure_dirs does
    not check), and every later /logs/verifier write or download dies with
    DownloadVerifierDirError. Declaring working_dir here makes the runtime create /workspace at
    container start, before the first exec.
    """
    gpu_section = ""
    if gpus:
        gpu_section = (
            f'    shm_size: "{DEFAULT_SHM_SIZE}"\n'
            "    deploy:\n"
            "      resources:\n"
            "        reservations:\n"
            "          devices:\n"
            "            - driver: nvidia\n"
            f"              count: {gpus}\n"
            "              capabilities: [gpu]\n"
        )
    return (
        "services:\n  main:\n    working_dir: /workspace\n"
        "    cap_drop: [NET_ADMIN, NET_RAW]\n"
        "    security_opt: [no-new-privileges:true]\n"
        + gpu_section
    )


class HarborAdapterError(RuntimeError):
    """Configuration or result error at the boundary between AutoRLBench and Harbor."""


# The task's environment/ tree (prepare.sh, source_manifest.json, selection manifests)
# describes the staged defect -- reading it in the sandbox is answer leakage, so no
# agent-facing flow may mount it or point a variable at it. Prepare is the only stage
# that legitimately sees the tree: it runs before `harbor run` (HarborPreparer), where
# TaskEvaluator._run_prepare mounts its own staged, randomly named copy. `unit.environment`
# stays on HarborTaskUnit for that staging and for archiving; nothing here consumes it.
# The 30 Nov 2026 full-site audit found agent trajectories reading /autorlbench/environment
# (source_manifest.json "staged_defect" prose, prepare.sh task-name headers, taco's
# selection/ truth lists), which is what this contract closes.


class HarborTaskMaterializer:
    """Materialize the selected AutoRLBench evaluations on the fly as a batch of Harbor tasks."""

    def materialize(
        self,
        units: Sequence[HarborTaskUnit],
        destination: Path,
        config: HarborEvaluationConfig,
    ) -> PreparedHarborTask:
        if not units:
            raise HarborAdapterError("at least one task is required")
        root = destination.resolve()
        # Harbor's -p/--path accepts "each subdirectory of a parent is a task", so batch and single-task share one shape.
        tasks_dir = ensure_dir(root / "tasks")
        prepared = PreparedHarborTask(root=root, tasks_dir=tasks_dir, units=units)
        self._reject_duplicate_task_names(units)
        for unit in units:
            self._materialize_one(unit, prepared.task_dir(unit), config)
        return prepared

    @staticmethod
    def _reject_duplicate_task_names(units: Sequence[HarborTaskUnit]) -> None:
        """Tasks with the same name would overwrite each other's output and could not be traced back from trials."""
        seen: Dict[str, Path] = {}
        for unit in units:
            name = f"{unit.package.task_id}-{unit.evaluation.level}"
            previous = seen.get(name)
            if previous is not None:
                raise HarborAdapterError(
                    f"duplicate Harbor task name {name!r} from "
                    f"{previous} and {unit.package.paths.root}"
                )
            seen[name] = unit.package.paths.root

    def _materialize_one(
        self,
        unit: HarborTaskUnit,
        task_dir: Path,
        config: HarborEvaluationConfig,
    ) -> None:
        package = unit.package
        evaluation = unit.evaluation
        ensure_dir(task_dir)

        self._write_instruction(evaluation, task_dir)
        self._write_environment(unit, task_dir)
        self._write_tests(unit, task_dir)
        self._write_solution(evaluation, task_dir)
        self._write_task_config(unit, task_dir, config)
        self._write_manifest(package, evaluation, task_dir, config)

    @staticmethod
    def _write_instruction(evaluation: EvaluationPaths, task_dir: Path) -> None:
        instruction = evaluation.instruction_md.read_text(encoding="utf-8")
        write_text(task_dir / "instruction.md", instruction)

    def _write_environment(self, unit: HarborTaskUnit, task_dir: Path) -> None:
        """environment/ holds only the workspace contents, no Dockerfile.

        task.toml declares `docker_image`, so Harbor starts the prebuilt image directly; and when environment/
        has no Dockerfile / docker-compose.yaml, Harbor uploads the whole directory to the workdir
        (/workspace) after the container starts. That is exactly the copy the agent modifies.

        With staging, use the copy prepare wrote (weights may have been downloaded into it); copying via hard links
        means tens of GB of weights are not duplicated on disk.
        """
        source = unit.workspace or unit.package.paths.workspace
        environment_dir = task_dir / "environment"
        for name in ("Dockerfile", "docker-compose.yaml"):
            if (source / name).exists():
                # Anything in environment/ would be treated by Harbor as a build definition, not an uploaded file.
                raise HarborAdapterError(
                    f"workspace of {unit.package.task_id!r} contains {name}; Harbor "
                    "would build it instead of using the prebuilt image"
                )
        link_tree(source, environment_dir)
        if not any(environment_dir.iterdir()):
            # Harbor does not upload an empty directory, so /workspace would not exist; leave a placeholder file.
            write_text(environment_dir / ".autorlbench-workspace", "")

    def _write_tests(self, unit: HarborTaskUnit, task_dir: Path) -> None:
        evaluation = unit.evaluation
        tests_dir = ensure_dir(task_dir / "tests")
        # Trusted helpers/control stay outside all agent and rerun mounts.
        from ..runtimes import graded_code, isolated_worker
        shutil.copy2(Path(graded_code.__file__), tests_dir / "graded_code.py")
        shutil.copy2(Path(isolated_worker.__file__), tests_dir / "isolated_worker.py")
        spec = self._load_run_spec(unit) if evaluation.level == "solution" else None
        control = {
            "level": evaluation.level, "image": self._docker_image(unit.package),
            "gpus": unit.package.environment.gpus or 0,
            "env": dict(unit.package.environment.env),
            "spec": None if spec is None else {
                "command": spec.command, "env": spec.expand_env(self._HARBOR_SPEC_PATHS),
                "timeout_s": spec.timeout_s, "log_roots": spec.log_roots,
            },
        }
        write_text(tests_dir / "autorlbench-rerun.json", json.dumps(control))
        copy_tree(evaluation.verifier, tests_dir / "verifier")
        if evaluation.level == "issue":
            from .. import issue_eval
            shutil.copy2(evaluation.ground_truth, tests_dir / "ground_truth.json")
            shutil.copytree(Path(issue_eval.__file__).parent, tests_dir / "issue_eval",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if evaluation.oracle.is_dir():
            copy_tree(evaluation.oracle, tests_dir / "oracle")
        else:
            shutil.copy2(evaluation.oracle, tests_dir / "oracle.md")

        test_script = tests_dir / "test.sh"
        write_text(test_script, self._verifier_wrapper(self._load_run_spec(unit)))
        test_script.chmod(0o755)
        # Separate verification uses tests/ as its build context and deliberately
        # does not inherit agent mounts or extra compose overlays. Give it its own
        # GPU reservation; Harbor uploads tests only into that container. Unsupported providers must
        # reject Docker Compose instead of sharing the agent container.
        compose = _render_compose_overlay(unit.package.environment.gpus or 0)
        write_text(tests_dir / "docker-compose.yaml", compose)

    @staticmethod
    def _load_run_spec(unit: HarborTaskUnit) -> Optional[RunSpec]:
        """Read the task's run_spec.json, turning a bad spec into a HarborAdapterError right here.

        There is no second chance to load it inside Harbor's verifier container -- the wrapper is a
        static script -- so all the validation happens at materialize time.
        """
        try:
            return load_run_spec(unit.package.paths.root, unit.package.task_id)
        except RunSpecError as exc:
            raise HarborAdapterError(str(exc)) from exc

    @staticmethod
    def _write_solution(evaluation: EvaluationPaths, task_dir: Path) -> None:
        """evaluations/<level>/solution/ becomes Harbor's solution/ as-is.

        Only `harbor run -a oracle` uploads it to the container and runs solve.sh, to verify end to end
        the "image + GPU + prepare outputs + verifier" chain; regular agents never see it.
        """
        source = evaluation.root / "solution"
        if not (source / "solve.sh").is_file():
            return
        copy_tree(source, task_dir / "solution")
        (task_dir / "solution" / "solve.sh").chmod(0o755)

    # These paths are constants inside Harbor's verifier container (see shared_env in
    # _write_task_config); a run_spec's $AUTORLBENCH_* references are expanded to literals here, so
    # the wrapper needs no substitution at run time.
    _HARBOR_SPEC_PATHS = {
        "AUTORLBENCH_WORKSPACE": "/workspace",
        "AUTORLBENCH_RESULTS": "/logs/artifacts",
    }

    @classmethod
    def _verifier_wrapper(cls, spec: Optional[RunSpec]) -> str:
        """Grade fresh artifacts only after the host confirms isolated rerun shutdown.

        Submitted training code runs in a separate offline container with no
        grading files or credentials. The host replaces collected experiment
        logs and provides a shutdown receipt before invoking this trusted
        wrapper. The grader never sources the submitted Python environment.
        Every solution task requires a nonempty report, including tasks without
        a run spec. Missing or inconsistent grader results are infrastructure
        failures and cannot authorize a positive reward.
        """
        rerun_section = """
# Submitted code has already run in a separate, offline container. A host-only
# adapter supplies the exit code after Docker proves every worker has stopped.
if [ -z "${AUTORLBENCH_RERUN_EXIT_CODE+x}" ]; then
  echo "autorlbench: isolated rerun receipt missing" >&2
  exit 96
fi
_rerun_status=$AUTORLBENCH_RERUN_EXIT_CODE
"""
        return f'''#!/usr/bin/env bash
set +e

# Never load workspace Python modules or prepare's training PYTHONPATH in the
# trusted grader. All startup paths are supplied by the host adapter.
unset BASH_ENV ENV PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1
cd /tests || exit 96
rm -f -- "$AUTORLBENCH_RESULTS/result.json" "$AUTORLBENCH_RESULTS/metrics.json" \
  /logs/verifier/autorlbench-result.json /logs/verifier/reward.txt /logs/verifier/reward.json
if [ "$AUTORLBENCH_EVALUATION_LEVEL" = "issue" ]; then
  # Never trust an Agent-supplied cache or prewritten grading detail artifact.
  rm -rf -- /logs/verifier/issue-cache
  rm -f -- /logs/verifier/issue-details.json
fi

# --- AutoRLBench report gate: no report.md, no rerun, no grading ----------
if [ "$AUTORLBENCH_EVALUATION_LEVEL" = "solution" ] && [ ! -s "$AUTORLBENCH_WORKSPACE/{REPORT_FILENAME}" ]; then
  echo "autorlbench: agent did not submit {REPORT_FILENAME} in the workspace; skipping rerun and verifier" >&2
  echo '{{"passed": false, "score": 0.0, "metrics": {{"failure": "agent did not submit {REPORT_FILENAME}"}}}}' > "$AUTORLBENCH_RESULTS/result.json"
  cp "$AUTORLBENCH_RESULTS/result.json" /logs/verifier/autorlbench-result.json
  printf '0\\n' > /logs/verifier/reward.txt
  exit 1
fi
if [ "$AUTORLBENCH_EVALUATION_LEVEL" = "solution" ]; then
  # Archive the report into results, same as the docker backend: the workspace is collected after the
  # run, and reviewing "what did the agent actually change" needs something to point at.
  cp "$AUTORLBENCH_WORKSPACE/{REPORT_FILENAME}" "$AUTORLBENCH_RESULTS/{REPORT_FILENAME}" 2>/dev/null || true
fi
{rerun_section}bash "$AUTORLBENCH_VERIFIER/test.sh"
verifier_status=$?
if [ "$verifier_status" -ne 0 ]; then
  # A failed verifier cannot authorize credit, including a partially written
  # success result left immediately before an exception or failed sandbox.
  python3 -I - "$AUTORLBENCH_RESULTS/result.json" "$verifier_status" <<'PY'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
try:
    result = json.loads(path.read_text())
    if not isinstance(result, dict):
        raise ValueError("result must be an object")
except (OSError, ValueError):
    result = {{"metrics": {{"infrastructure_errors": ["verifier failed without a fresh result"]}}}}
metrics = result.get("metrics")
if not isinstance(metrics, dict):
    metrics = {{}}
if result.get("passed") is True or result.get("pass") is True or result.get("score", 0) != 0:
    metrics["infrastructure_errors"] = ["verifier reported credit despite an unsuccessful exit"]
metrics["verifier_exit_code"] = int(sys.argv[2])
result.update(passed=False, score=0.0, metrics=metrics)
if "pass" in result:
    result["pass"] = False
path.write_text(json.dumps(result) + "\\n")
PY
  cp "$AUTORLBENCH_RESULTS/result.json" /logs/verifier/autorlbench-result.json
  printf '0\\n' > /logs/verifier/reward.txt
  exit "$verifier_status"
fi

# Partial logs can contain passing metrics even though training crashed or timed out.
# Keep the diagnostic result, but the completed experiment is a prerequisite for credit.
if [ "${{_rerun_status:-0}}" -ne 0 ]; then
  python3 - "$AUTORLBENCH_RESULTS/result.json" "$_rerun_status" <<'PY'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
try:
    previous = json.loads(path.read_text())
except (OSError, ValueError):
    previous = None
path.write_text(json.dumps({{
    "passed": False, "score": 0.0,
    "metrics": {{"failure": "system rerun failed", "rerun_exit_code": int(sys.argv[2]),
                "verifier_result": previous}}
}}) + "\\n")
PY
  cp "$AUTORLBENCH_RESULTS/result.json" /logs/verifier/autorlbench-result.json
  printf '0\\n' > /logs/verifier/reward.txt
  exit 1
fi

# Put the structured result in the verifier log so remote Harbor environments download it too.
result_file="$AUTORLBENCH_RESULTS/result.json"
if [ -f "$result_file" ]; then
  cp "$result_file" /logs/verifier/autorlbench-result.json
fi

# Harbor consumes only the top-level score, never nested diagnostic scores.
score=""
if [ -f "$result_file" ]; then
  score="$(python3 -I - "$result_file" <<'PY'
import json
import math
import sys
with open(sys.argv[1]) as stream:
    result = json.load(stream)
score = result.get("score")
if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
    raise ValueError("fresh verifier result must have a finite score between zero and one")
print(0 if result.get("passed") is False or result.get("pass") is False else score)
PY
)"
fi
if [ -z "$score" ]; then
  echo '{{"passed": false, "score": 0.0, "metrics": {{"infrastructure_errors": ["verifier did not produce a fresh result with a valid top-level score"]}}}}' > "$result_file"
  cp "$result_file" /logs/verifier/autorlbench-result.json
  printf '0\\n' > /logs/verifier/reward.txt
  exit 96
fi

printf '%s\\n' "$score" > /logs/verifier/reward.txt
exit "$verifier_status"
'''

    @staticmethod
    def _docker_image(package: TaskPackage) -> str:
        try:
            return required_environment_image(package).tag
        except SchemaError as exc:
            raise HarborAdapterError(str(exc)) from exc

    def _write_task_config(
        self,
        unit: HarborTaskUnit,
        task_dir: Path,
        config: HarborEvaluationConfig,
    ) -> None:
        package, evaluation = unit.package, unit.evaluation
        oracle_path = "/tests/oracle.md" if evaluation.oracle.is_file() else "/tests/oracle"
        task_name = unit.harbor_task_name
        title = "AutoRLBench task"
        docker_image = self._docker_image(package)

        # Shared by both stages: mount paths, offline switches, and BASH_ENV so `bash -c` also loads
        # the activate hook (Harbor does not start a login shell).
        shared_env = {
            "AUTORLBENCH_EVALUATION_LEVEL": evaluation.level,
            "AUTORLBENCH_WORKSPACE": "/workspace",
            "AUTORLBENCH_RESULTS": "/logs/artifacts",
            "AUTORLBENCH_VISIBLE_TASK": "/autorlbench",
            "AUTORLBENCH_PREPARED": PREPARED_DIR,
            "AUTORLBENCH_MODELS": "",
            "AUTORLBENCH_DATASETS": "",
            # Empty by contract (see the environment note above the materializer): the
            # harbor job mounts nothing at /autorlbench/environment, and the variable is
            # kept as an empty key -- not dropped -- so isolation probes can assert it.
            "AUTORLBENCH_ENVIRONMENT": "",
            "BASH_ENV": ACTIVATE_HOOK,
            **OFFLINE_ENV,
        }
        # AUTORLBENCH_TASK_ID is deliberately NOT in shared_env: many task ids spell out the
        # diagnosis (e.g. "context_parallel_oom"), and shared_env reaches the agent container.
        # The agent stage gets a neutral placeholder; the verifier stage keeps the real id --
        # the trial-to-task result mapping reads Harbor task names, not this variable.
        agent_env = {
            **shared_env,
            "AUTORLBENCH_TASK_ID": "task",
            "AUTORLBENCH_TASK_ROOT": "/autorlbench",
            "AUTORLBENCH_STAGE": "agent",
        }
        verifier_env = {
            **shared_env,
            "AUTORLBENCH_TASK_ID": package.task_id,
            "AUTORLBENCH_TASK_ROOT": "/tests",
            "AUTORLBENCH_ORACLE": oracle_path,
            "AUTORLBENCH_VERIFIER": "/tests/verifier",
            "AUTORLBENCH_STAGE": "verifier",
            "AUTORLBENCH_JUDGE_PROVIDER": "openai-compatible",
            "OPENAI_BASE_URL": "${OPENAI_BASE_URL:-https://api.openai.com/v1}",
            "OPENAI_API_KEY": "${OPENAI_API_KEY:-}",
        }
        if config.judge_model:
            verifier_env["AUTORLBENCH_JUDGE_MODEL"] = config.judge_model
        if evaluation.level == "issue":
            verifier_env.update({
                "AUTORLBENCH_GROUND_TRUTH": "/tests/ground_truth.json",
                "AUTORLBENCH_ISSUE_EVALUATOR": "/tests/issue_eval/runner.py",
                "AUTORLBENCH_ISSUE_CACHE": "/logs/verifier/issue-cache",
                "AUTORLBENCH_ISSUE_DETAILS": "/logs/verifier/issue-details.json",
                "AUTORLBENCH_ISSUE_VOTES": str(config.issue_votes),
                "AUTORLBENCH_JUDGE_TIMEOUT_S": str(config.judge_timeout_s),
                "AUTORLBENCH_JUDGE_MODEL": config.judge_model or "${AUTORLBENCH_JUDGE_MODEL:-gpt-5.6-terra}",
                "AUTORLBENCH_RUN_ID": task_dir.name,
            })
            if config.extract_model:
                verifier_env["AUTORLBENCH_EXTRACT_MODEL"] = config.extract_model

        # Task-declared env goes to both stages. AUTORLBENCH_* cannot get in;
        # EnvironmentPlan already filtered it.
        for key, value in package.environment.env.items():
            agent_env[key] = value
            verifier_env[key] = value

        # Harbor caps the whole verifier phase with one timeout. For solution tasks the rerun
        # (training) runs *inside* that phase, internally bounded by run_spec.timeout_s; without
        # an explicit value Harbor uses its 600s default and kills the rerun after 10 minutes
        # (VerifierTimeoutError) -- hours of training discarded on a timeout nobody asked for. So
        # set the verifier timeout to the rerun budget plus grading headroom. Specs without a
        # timeout_s use the same finite fallback as the isolated rerun. Graders
        # without a rerun still need their own budget for isolated probes.
        spec = self._load_run_spec(unit)
        verifier_timeout_line = ""
        if evaluation.level == "solution":
            rerun_budget = (spec.timeout_s or 86400) if spec is not None else 0
            grading_budget = self._VERIFIER_GRADING_BUDGETS.get(
                package.task_id, self._VERIFIER_GRADING_HEADROOM_SEC)
            verifier_timeout_line = (
                f"timeout_sec = {int(rerun_budget) + grading_budget}\n"
            )
        else:
            # A verdict fallback, entity extraction, C votes and evidence each
            # retry malformed responses. Do not inherit Harbor's 600s cap.
            verifier_timeout_line = f"timeout_sec = {max(1800, (config.issue_votes + 3) * 9 * config.judge_timeout_s + 120)}\n"
        task_toml = f'''schema_version = "1.4"

artifacts = [{{ source = "/workspace" }}, {{ source = "{PREPARED_DIR}" }}]

[task]
name = {self._toml_string(task_name)}
description = {self._toml_string(title)}

[metadata]
autorlbench_task_id = {self._toml_string(package.task_id)}
autorlbench_evaluation_level = {self._toml_string(evaluation.level)}

[agent]
network_mode = {self._toml_string(config.agent_network)}

[verifier]
environment_mode = "separate"
network_mode = {self._toml_string(config.verifier_network)}
{verifier_timeout_line}
[verifier.environment]
docker_image = {self._toml_string(docker_image)}
workdir = "/workspace"
build_timeout_sec = {self._environment_start_timeout(task_dir / "environment")}

[verifier.environment.env]
AUTORLBENCH_STAGE = "verifier"

[environment]
docker_image = {self._toml_string(docker_image)}
workdir = "/workspace"
build_timeout_sec = {self._environment_start_timeout(task_dir / "environment")}

[environment.healthcheck]
command = {self._toml_string(_agent_isolation_command())}
timeout_sec = 300
retries = 1

[environment.env]
{self._toml_env(agent_env)}

[verifier.env]
{self._toml_env(verifier_env)}
'''
        write_text(task_dir / "task.toml", task_toml)

    # Grading (test.sh: read the training logs, maybe call a judge model) runs after the rerun
    # inside the same verifier timeout; give it its own budget so it cannot eat into the rerun's.
    _VERIFIER_GRADING_HEADROOM_SEC = 1800
    # Reference capture and candidate GPU measurement each have a 3600s limit;
    # allow additional time for model transfer and fixed-asset validation.
    _VERIFIER_GRADING_BUDGETS = {
        "qwen3vl_geo3k": 9000,
        # SWE performs two 2400s passes; query-pool runs 38 cases at up to
        # 120s each. Reserve time for fresh isolated executions and transfers.
        "swe_grader_silent_mislabel": 6600,
        "query_pool_gate_divergence": 6600,
    }

    # Base budget for environment startup: covers container start + prepare.sh (which for
    # fetch-at-prepare tasks downloads models/datasets from HF, unpacks, verifies them). Fetch
    # tasks carry almost no uploadable bytes in environment/, so the +60s/GB term never kicks in
    # and the base itself must be enough for one cold prepare to finish.
    _ENVIRONMENT_START_BASE_SEC = 1800
    # Conservative `docker compose cp` throughput: 60s per GB.
    _ENVIRONMENT_START_SEC_PER_GB = 60

    @classmethod
    def _environment_start_timeout(cls, environment_dir: Path) -> int:
        """In Harbor, build_timeout_sec covers the whole environment startup, including the environment/ upload.

        Tasks where prepare downloads weights into workspace (slime_retool, about 16GB) would time out under the
        default 600s before the agent even starts, so it is relaxed according to the actual upload size.
        """
        size = sum(
            path.stat().st_size
            for path in environment_dir.rglob("*")
            if path.is_file() and not path.is_symlink()
        )
        gigabytes = -(-size // (1 << 30))
        return cls._ENVIRONMENT_START_BASE_SEC + cls._ENVIRONMENT_START_SEC_PER_GB * gigabytes

    @classmethod
    def _toml_env(cls, env: Dict[str, str]) -> str:
        return "\n".join(
            f"{key} = {cls._toml_string(value)}" for key, value in env.items()
        )

    @staticmethod
    def _toml_string(value: str) -> str:
        return json.dumps(value, ensure_ascii=False)

    @staticmethod
    def _write_manifest(
        package: TaskPackage,
        evaluation: EvaluationPaths,
        task_dir: Path,
        config: HarborEvaluationConfig,
    ) -> None:
        payload = {
            "adapter": "autorlbench-harbor",
            "task_id": package.task_id,
            "evaluation_level": evaluation.level,
            "verifier_mode": "separate",
            "docker_image": HarborTaskMaterializer._docker_image(package),
            "source_task": str(package.paths.root),
        }
        write_text(
            task_dir / "adapter-manifest.json",
            json.dumps(payload, indent=2, ensure_ascii=False),
        )


class HarborRunner:
    """Launch Harbor via its CLI to avoid coupling to Harbor's Python version and internal API."""

    _TASK_PATH_ARGS = {"-p", "--path"}
    # AutoRLBench decides mounts from prepare outputs, while Harbor's --mounts applies to the whole job,
    # so each unit gets its own job; a user-supplied copy would only override the prepared mount.
    _MOUNT_ARGS = {"--mounts", "--mounts-json"}
    _SANDBOX_OVERRIDE_ARGS = {
        "--extra-docker-compose", "--config", "-c", "--environment-kwarg", "--ek",
        "--stream", "--no-delete",
    }

    def run(
        self,
        prepared: PreparedHarborTask,
        config: HarborEvaluationConfig,
        job_name_suffix: Optional[str] = None,
        run_log: Optional[HarborRunLog] = None,
    ) -> HarborRun:
        harbor_args = list(config.harbor_args)
        self._validate_harbor_args(harbor_args)
        harbor_args = guarded_agent_args(harbor_args)
        harbor_args = guarded_environment_args(harbor_args)
        mounts = self._mounts(prepared, config)

        archive_name = self._option_value(harbor_args, "--job-name")
        archive_parent = self._option_value(harbor_args, "-o", "--jobs-dir")
        if archive_name is not None and job_name_suffix:
            archive_name = f"{archive_name}-{job_name_suffix}"
        archive_parent = Path(archive_parent or (run_log.root if run_log else "jobs")).expanduser().resolve()
        archive_name = archive_name or ("harbor-job" if run_log else self._job_name())
        archive_dir = archive_parent / archive_name
        if archive_dir.exists():
            raise HarborAdapterError(f"job archive already exists: {archive_dir}")

        # Harbor bind-mounts its log directories. The host-facing output path
        # contains the true task id, so use an unrelated runtime path and move
        # the completed job there only after every container has stopped.
        jobs_dir_value = str((prepared.root / "runtime-jobs").resolve())
        job_name = f"job-{uuid.uuid4().hex}"
        runtime_job_dir = Path(jobs_dir_value) / job_name
        cleaned_args = []
        skip_value = False
        for arg in harbor_args:
            if skip_value:
                skip_value = False
                continue
            name, separator, _ = arg.partition("=")
            if name in {"--job-name", "--jobs-dir", "-o"}:
                skip_value = not separator
                continue
            cleaned_args.append(arg)
        harbor_args = cleaned_args
        injected_args = ["--jobs-dir", jobs_dir_value, "--job-name", job_name]
        write_text(prepared.root / "job-archive.json", json.dumps({
            "runtime_job_dir": str(runtime_job_dir), "archive_job_dir": str(archive_dir),
        }, indent=2) + "\n")

        # Harbor runs through pipes here, and its (Y/n) confirmation prompt cannot be answered
        # interactively -- worse, the prompt carries no trailing newline, so it sits invisible in
        # the pipe buffer and the whole run looks hung. Inject --yes so Harbor prints the env
        # variables it is about to load and continues instead of waiting for Enter.
        if not any(arg in ("-y", "--yes") for arg in harbor_args):
            injected_args.append("--yes")

        # Remote search tools execute outside the container's egress boundary.
        injected_args.extend(["--agent-kwarg", "disable_web_search=true"])

        caller_cwd = Path.cwd().resolve()
        argv = [
            *config.harbor_command,
            "run",
            "--path",
            str(prepared.tasks_dir),
            *injected_args,
            "--mounts-json",
            json.dumps(mounts),
            *self._compose_overlay_args(prepared),
            *harbor_args,
        ]

        if run_log is not None:
            # Harbor itself is quiet on a pipe: its live progress goes to the job directory's
            # job.log, not to this process's stdout. Point the operator there, since harbor.log
            # only mirrors the little the CLI prints.
            jobs_dir = Path(jobs_dir_value).expanduser()
            if not jobs_dir.is_absolute():
                jobs_dir = caller_cwd / jobs_dir
            live_job_dir = jobs_dir / job_name
            run_log.log(
                f"harbor job running; live progress: {live_job_dir / 'job.log'}, "
                f"trial detail: {live_job_dir / '<trial>' / 'trial.log'}, "
                f"console mirror: {run_log.harbor_log_path}"
            )

        started = time.monotonic()
        display_argv = shlex.join(self._redact_argv(argv))
        print(f"[autorlbench] Starting Harbor: {display_argv}", file=sys.stderr, flush=True)
        try:
            completed = self._run_streaming(
                argv,
                caller_cwd,
                log_path=run_log.harbor_log_path if run_log is not None else None,
            )
            command = CommandResult(
                argv=self._redact_argv(argv),
                returncode=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
                timed_out=False,
                duration_s=time.monotonic() - started,
                cwd=str(caller_cwd),
            )
        except FileNotFoundError as exc:
            executable = config.harbor_command[0]
            raise HarborAdapterError(f"Harbor command not found: {executable}") from exc
        finally:
            if runtime_job_dir.exists():
                archive_parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(runtime_job_dir), str(archive_dir))
                shutil.copy2(prepared.root / "job-archive.json", archive_dir / "autorlbench-job-archive.json")
        return HarborRun(command=command, job_dir=archive_dir)

    @staticmethod
    def _run_streaming(
        argv: Sequence[str],
        cwd: Path,
        log_path: Optional[Path] = None,
    ) -> subprocess.CompletedProcess:
        """Stream Harbor output live while keeping a copy for the evaluation report and locating results.

        With log_path, every line also lands in that one file as it is forwarded, so the run's
        harbor.log is complete even if the whole process is killed mid-run -- the replacement for
        piping the command through tee by hand.
        """
        with subprocess.Popen(
            argv,
            cwd=str(cwd),
            # Custom agent adapters execute in Harbor's host process. Make the
            # same trusted checkout importable even when Harbor uses another venv.
            env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (
                str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")
            )))},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        ) as process:
            stdout_chunks: list[str] = []
            stderr_chunks: list[str] = []
            log_file = (
                open(log_path, "w", encoding="utf-8") if log_path is not None else None
            )

            def forward(source, target, chunks: list[str]) -> None:
                for line in iter(source.readline, ""):
                    chunks.append(line)
                    target.write(line)
                    target.flush()
                    if log_file is not None:
                        log_file.write(line)
                        log_file.flush()

            assert process.stdout is not None
            assert process.stderr is not None
            threads = (
                threading.Thread(
                    target=forward,
                    args=(process.stdout, sys.stdout, stdout_chunks),
                    daemon=True,
                ),
                threading.Thread(
                    target=forward,
                    args=(process.stderr, sys.stderr, stderr_chunks),
                    daemon=True,
                ),
            )
            for thread in threads:
                thread.start()
            returncode = process.wait()
            for thread in threads:
                thread.join()
            if log_file is not None:
                log_file.close()

        return subprocess.CompletedProcess(
            args=list(argv),
            returncode=returncode,
            stdout="".join(stdout_chunks),
            stderr="".join(stderr_chunks),
        )

    @classmethod
    def _validate_harbor_args(cls, args: Sequence[str]) -> None:
        """--path must point to the generated tasks; other arguments keep their Harbor meaning."""
        validate_agent_network_args(args)
        for arg in args:
            name = arg.split("=", 1)[0]
            if name in cls._SANDBOX_OVERRIDE_ARGS:
                raise ValueError(
                    f"{name} can override the managed agent isolation policy; "
                    "pass supported Harbor CLI options individually"
                )
            if name in cls._TASK_PATH_ARGS:
                raise ValueError(
                    f"{name} is managed by the AutoRLBench task materializer; "
                    "pass the AutoRLBench task as task_root"
                )
            if name in cls._MOUNT_ARGS:
                raise ValueError(
                    f"{name} is managed by AutoRLBench; --models-dir / --datasets-dir "
                    "configure prepare-only caches"
                )

    @staticmethod
    def _mounts(
        prepared: PreparedHarborTask,
        config: HarborEvaluationConfig,
    ) -> list[Dict[str, Any]]:
        """Only the task's prepared outputs, read-only.

        The task's environment/ is deliberately NOT among them: it carries prepare.sh,
        source_manifest.json and selection manifests that describe the staged defect, and
        prepare already ran before `harbor run` (HarborPreparer), so no runtime consumer
        needs it -- mounting it only leaks the answer into the sandbox (see the environment
        note above the materializer). Matches the mounts agent / verifier see in docker
        evaluation; the only writable one is the /workspace Harbor uploads.
        """
        if len(prepared.units) != 1:
            raise HarborAdapterError(
                "Harbor mounts apply to the whole job; run one AutoRLBench task per job"
            )
        unit = prepared.units[0]
        pairs = []
        if unit.prepared is not None:
            pairs.append((unit.prepared, PREPARED_DIR))
        return [
            {
                "type": "bind",
                "source": str(Path(source).resolve()),
                "target": target,
                "read_only": True,
            }
            for source, target in pairs
        ]

    @staticmethod
    def _compose_overlay_args(prepared: PreparedHarborTask) -> list[str]:
        """Synthesize a compose overlay per task and hand it to Harbor.

        GPU tasks get device reservations and shm_size from it: Harbor's docker environment
        declaration does not support GPUs, and only a compose override on the `main` service takes
        effect. The overlay's content (device reservation + shm_size) is decided entirely by the
        task.toml environment.gpus count, so tasks no longer carry their own
        docker-compose.yaml -- those files were identical apart from the card count, and are now
        generated here in one place. It is written under prepared.root (which lives as long as the
        job and is cleaned up afterwards) and passed via --extra-docker-compose; it cannot go into
        the generated task's environment/ (with a compose file there, Harbor stops uploading the
        workspace).

        The overlay is emitted for every task, not only GPU ones: its working_dir entry is what
        makes the task.toml workdir usable before Harbor uploads the workspace (see
        _render_compose_overlay).
        """
        overlays = []
        for index, unit in enumerate(prepared.units):
            gpus = unit.package.environment.gpus
            compose = prepared.root / f"autorlbench-compose-{index}.yaml"
            write_text(compose, _render_compose_overlay(int(gpus) if gpus else 0))
            overlays.extend(["--extra-docker-compose", str(compose.resolve())])
        return overlays

    @staticmethod
    def _replace_option(args: Sequence[str], name: str, value: str) -> list[str]:
        result = []
        skip = False
        for index, arg in enumerate(args):
            if skip:
                skip = False
                continue
            if arg == name:
                result.extend([name, value])
                skip = True
            elif arg.startswith(name + "="):
                result.append(f"{name}={value}")
            else:
                result.append(arg)
        return result

    @staticmethod
    def _option_value(args: Sequence[str], *names: str) -> Optional[str]:
        value = None
        for index, arg in enumerate(args):
            for name in names:
                if arg == name:
                    if index + 1 >= len(args):
                        raise ValueError(f"missing value for Harbor argument {name}")
                    value = args[index + 1]
                elif arg.startswith(name + "="):
                    value = arg.split("=", 1)[1]
        return value

    @staticmethod
    def _redact_argv(argv: Sequence[str]) -> list[str]:
        sensitive = re.compile(
            r"(?i)([A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD)[A-Z0-9_]*)=([^\s]+)"
        )
        return [sensitive.sub(r"\1=<redacted>", arg) for arg in argv]

    @staticmethod
    def _reported_job_dir(stdout: str, cwd: Path) -> Optional[Path]:
        """Read the actual result directory from Harbor's stable completion message."""
        for line in reversed(stdout.splitlines()):
            match = re.search(r"Results written to (.+?result\.json)\s*$", line)
            if match is None:
                continue
            result_path = Path(match.group(1)).expanduser()
            if not result_path.is_absolute():
                result_path = cwd / result_path
            return result_path.resolve().parent
        return None

    @staticmethod
    def _job_name() -> str:
        timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
        return f"autorlbench-{timestamp}-{uuid.uuid4().hex[:8]}"


class HarborResultMapper:
    """Read one Harbor job and convert all of its trial results."""

    def map(
        self,
        prepared: PreparedHarborTask,
        run: HarborRun,
        config: HarborEvaluationConfig,
    ) -> HarborEvaluationReport:
        if not (run.job_dir / "result.json").is_file() and run.command.returncode != 0:
            raise HarborAdapterError(
                "Harbor command failed with exit code "
                f"{run.command.returncode}; no job result was written to {run.job_dir}"
            )
        job_result = self._read_json(run.job_dir / "result.json", "Harbor job result")
        trials = self._trial_results(run.job_dir, job_result)
        units = prepared.units_by_task_name

        results = []
        for trial in trials:
            if not isinstance(trial, dict):
                raise HarborAdapterError("Harbor trial result must be a JSON object")
            unit = self._unit_for_trial(trial, units, prepared.units)
            results.append(self._map_trial(unit, run, config, trial))

        report = HarborEvaluationReport(
            task_ids=[unit.package.task_id for unit in prepared.units],
            evaluation_level=config.evaluation_level,
            trials=results,
            report_dir=run.job_dir,
            command=run.command,
        )
        write_artifact_text(
            run.job_dir / "autorlbench-report.json",
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
            trusted_parent=run.job_dir,
        )
        return report

    @staticmethod
    def _unit_for_trial(
        trial: Dict[str, Any],
        units: Dict[str, HarborTaskUnit],
        all_units: Sequence[HarborTaskUnit],
    ) -> HarborTaskUnit:
        """Map a trial back to its AutoRLBench task by Harbor's task_name."""
        task_name = trial.get("task_name")
        if isinstance(task_name, str) and task_name in units:
            return units[task_name]
        # In a single-task batch a missing task_name can still be attributed unambiguously; older Harbor versions rely on this.
        if task_name is None and len(all_units) == 1:
            return all_units[0]
        raise HarborAdapterError(
            f"Harbor trial task_name {task_name!r} does not match any "
            f"materialized task: {', '.join(sorted(units))}"
        )

    def _trial_results(
        self,
        job_dir: Path,
        job_result: Dict[str, Any],
    ) -> list[Dict[str, Any]]:
        """Current Harbor writes full results in each trial directory; the job result keeps only the summary."""
        trials = []
        try:
            children = sorted(job_dir.iterdir(), key=lambda path: path.name)
        except OSError as exc:
            raise HarborAdapterError(f"failed to inspect Harbor job: {job_dir}") from exc

        for child in children:
            result_path = child / "result.json"
            if not child.is_dir() or not result_path.is_file():
                continue
            trial = self._read_json(result_path, "Harbor trial result")
            if trial.get("trial_name") != child.name:
                raise HarborAdapterError(
                    f"Harbor trial_name does not match its directory: {child}"
                )
            trials.append(trial)
        if trials:
            return trials

        # Support older Harbor versions that still embed trial_results in job/result.json.
        embedded = job_result.get("trial_results")
        if isinstance(embedded, list) and embedded:
            return embedded
        raise HarborAdapterError("Harbor job must contain at least one trial result")

    def _map_trial(
        self,
        unit: HarborTaskUnit,
        run: HarborRun,
        config: HarborEvaluationConfig,
        trial: Dict[str, Any],
    ) -> EvaluationResult:
        package = unit.package
        evaluation = unit.evaluation
        trial_dir = self._trial_dir(run.job_dir, trial.get("trial_name"))

        # Install-only runs stage the environment without running the agent or verification.
        # Harbor only collects the /workspace artifact as part of the agent-run/verify path, so a
        # *successful* install-only trial legitimately has no artifact manifest. Do not flag that
        # absence as an infrastructure error.
        trial_config = trial.get("config")
        install_only = bool(
            isinstance(trial_config, dict) and trial_config.get("install_only")
        )
        artifact_error = (
            None if install_only else self._workspace_artifact_error(
                trial_dir, prepared_required=unit.prepared is not None
            )
        )
        result_error = None
        try:
            autorlbench_result = self._read_autorlbench_result(trial_dir, required=not install_only)
        except HarborAdapterError as error:
            autorlbench_result = {}
            result_error = str(error)
        rewards = self._rewards(trial)
        metrics = self._metrics(autorlbench_result, rewards, trial, config)

        infrastructure_errors = []
        if result_error:
            infrastructure_errors.append(result_error)
        infrastructure_errors.extend(metrics.get("infrastructure_errors") or [])
        if not install_only and trial.get("verifier_environment_mode") != "separate":
            infrastructure_errors.append("Harbor did not use an isolated verifier environment")
        if run.command.returncode != 0 or run.command.timed_out:
            infrastructure_errors.append(
                f"Harbor command failed with exit code {run.command.returncode}"
            )
        if trial.get("exception_info"):
            exception = trial["exception_info"]
            message = (
                exception.get("exception_message")
                if isinstance(exception, dict)
                else exception
            )
            infrastructure_errors.append(f"Harbor trial exception: {message}")
        if artifact_error:
            infrastructure_errors.append(artifact_error)
        workspace_dir = trial_dir / "artifacts" / "workspace"
        workspace_after_hash = ""
        if not install_only:
            try:
                workspace_after_hash = untrusted_tree_digest(workspace_dir, trusted_parent=trial_dir)
            except (OSError, ValueError) as error:
                infrastructure_errors.append(f"unsafe Harbor workspace artifact: {error}")
        if infrastructure_errors:
            metrics["infrastructure_errors"] = infrastructure_errors

        score = self._score(metrics)
        passed = not infrastructure_errors and self._passed(metrics, score)

        result = EvaluationResult(
            task_id=package.task_id,
            evaluation_level=evaluation.level,
            passed=passed,
            score=score if not infrastructure_errors else 0.0,
            metrics=metrics,
            report_dir=trial_dir,
            # Agent/model/backend and similar info follow Harbor's native command and job config.
            workspace_before_hash=unit.workspace_before_hash,
            workspace_after_hash=workspace_after_hash,
            metadata=package.metadata,
        )
        self._write_adapter_outputs(trial_dir, run.command, result)
        return result

    @staticmethod
    def _trial_dir(job_dir: Path, trial_name: Any) -> Path:
        if not isinstance(trial_name, str) or not trial_name:
            raise HarborAdapterError("Harbor trial result is missing trial_name")
        if Path(trial_name).name != trial_name or trial_name in {".", ".."}:
            raise HarborAdapterError("Harbor trial_name escapes its job directory")
        trial_dir = job_dir.absolute() / trial_name
        if trial_dir.is_symlink() or not trial_dir.is_dir():
            raise HarborAdapterError(f"Harbor trial directory not found: {trial_dir}")
        return trial_dir

    def _workspace_artifact_error(
        self, trial_dir: Path, *, prepared_required: bool = False
    ) -> Optional[str]:
        manifest_path = trial_dir / "artifacts" / "manifest.json"
        try:
            manifest = json.loads(read_untrusted_file(manifest_path, trusted_parent=trial_dir))
        except FileNotFoundError:
            return "Harbor artifact manifest is missing"
        except (OSError, ValueError, UnicodeError) as exc:
            return f"Harbor artifact manifest is invalid: {exc}"
        entries = manifest.get("entries") if isinstance(manifest, dict) else manifest
        if not isinstance(entries, list):
            return "Harbor artifact manifest must contain a list"
        workspace_entries = [
            entry
            for entry in entries
            if isinstance(entry, dict) and entry.get("source") == "/workspace"
        ]
        if not workspace_entries:
            return "Harbor did not record the /workspace artifact"
        failed = [
            entry.get("status")
            for entry in workspace_entries
            if entry.get("status") not in {"ok", "empty"}
        ]
        if failed:
            return f"Harbor failed to collect /workspace artifact: {', '.join(map(str, failed))}"
        if not (trial_dir / "artifacts" / "workspace").is_dir():
            return "Harbor /workspace artifact directory is missing"
        if prepared_required:
            prepared_entries = [entry for entry in entries if isinstance(entry, dict) and entry.get("source") == PREPARED_DIR]
            if not prepared_entries or any(entry.get("status") not in {"ok", "empty"} for entry in prepared_entries):
                return "Harbor failed to collect prepared inputs for isolated verification"
            if not (trial_dir / "artifacts" / PREPARED_DIR.lstrip("/")).is_dir():
                return "Harbor prepared artifact directory is missing"
        return None

    def _read_autorlbench_result(self, trial_dir: Path, *, required: bool = True) -> Dict[str, Any]:
        # Only the separate verifier's fresh result is authoritative. Agent
        # artifacts and Harbor's reward summary are not a fallback for its absence.
        path = trial_dir / "verifier" / "autorlbench-result.json"
        try:
            raw = read_untrusted_file(path, trusted_parent=trial_dir)
        except FileNotFoundError as exc:
            if not required:
                return {}
            raise HarborAdapterError("AutoRLBench verifier result is missing") from exc
        except (OSError, ValueError) as exc:
            raise HarborAdapterError("unsafe AutoRLBench verifier result") from exc
        try:
            payload = json.loads(raw)
        except (ValueError, UnicodeError) as exc:
            raise HarborAdapterError("invalid AutoRLBench verifier result") from exc
        if not isinstance(payload, dict):
            raise HarborAdapterError("AutoRLBench verifier result must be a JSON object")
        score = payload.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise HarborAdapterError("AutoRLBench verifier result must have a valid top-level score")
        if any(key in payload and not isinstance(payload[key], bool) for key in ("passed", "pass")):
            raise HarborAdapterError("AutoRLBench verifier result has an invalid pass flag")
        return payload

    @staticmethod
    def _rewards(trial: Dict[str, Any]) -> Dict[str, float]:
        verifier_result = trial.get("verifier_result")
        rewards = verifier_result.get("rewards") if isinstance(verifier_result, dict) else None
        if not isinstance(rewards, dict):
            return {}
        return {
            str(key): float(value)
            for key, value in rewards.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }

    @staticmethod
    def _metrics(
        autorlbench_result: Dict[str, Any],
        rewards: Dict[str, float],
        trial: Dict[str, Any],
        config: HarborEvaluationConfig,
    ) -> Dict[str, Any]:
        metrics: Dict[str, Any] = {}
        nested = autorlbench_result.get("metrics")
        if isinstance(nested, dict):
            metrics.update({key: value for key, value in nested.items() if key not in {"passed", "pass", "score"}})
        for key in ("passed", "score"):
            if key in autorlbench_result:
                metrics[key] = autorlbench_result[key]
        for key, value in autorlbench_result.items():
            if key not in {"metrics", "passed", "score"} and key not in metrics:
                metrics[key] = value
        if autorlbench_result.get("passed") is False or autorlbench_result.get("pass") is False:
            metrics["passed"] = False
        metrics["harbor_rewards"] = rewards
        metrics["harbor_verifier_mode"] = (
            trial.get("verifier_environment_mode") or "unknown"
        )
        return metrics

    @staticmethod
    def _score(metrics: Dict[str, Any]) -> Optional[float]:
        if metrics.get("passed") is False:
            return 0.0
        score = metrics.get("score")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            return float(score)
        return None

    @staticmethod
    def _passed(metrics: Dict[str, Any], score: Optional[float]) -> bool:
        if isinstance(metrics.get("passed"), bool):
            return metrics["passed"]
        return score == 1.0

    @staticmethod
    def _read_json(path: Path, label: str) -> Dict[str, Any]:
        try:
            payload = json.loads(read_untrusted_file(path, trusted_parent=path.parent))
        except (OSError, ValueError, UnicodeError) as exc:
            raise HarborAdapterError(f"failed to read {label}: {path}") from exc
        if not isinstance(payload, dict):
            raise HarborAdapterError(f"{label} must be a JSON object: {path}")
        return payload

    @staticmethod
    def _write_adapter_outputs(
        trial_dir: Path,
        command: CommandResult,
        result: EvaluationResult,
    ) -> None:
        write_artifact_text(
            trial_dir / "autorlbench-harbor-command.json",
            json.dumps(command.to_dict(), indent=2, ensure_ascii=False),
            trusted_parent=trial_dir,
        )
        write_artifact_text(
            trial_dir / "report.json",
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
            trusted_parent=trial_dir,
        )


class HarborPreparer:
    """Run the task's prepare.sh in the same image before `harbor run`.

    Prepare is the only stage with network: it downloads models and datasets and writes prepared/env. It stays out of Harbor:
    Harbor's agent / verifier are offline, and a job has no slot for "run a setup step first".
    It reuses TaskEvaluator's staging and prepare logic, identical to docker evaluation.
    """

    def __init__(self, evaluator: Optional[TaskEvaluator] = None) -> None:
        self._evaluator = evaluator

    @property
    def evaluator(self) -> TaskEvaluator:
        if self._evaluator is None:
            self._evaluator = TaskEvaluator("docker")
        return self._evaluator

    def prepare(
        self,
        unit: HarborTaskUnit,
        work_dir: Path,
        config: HarborEvaluationConfig,
        run_log: Optional[HarborRunLog] = None,
    ) -> HarborTaskUnit:
        package = unit.package
        try:
            image = required_environment_image(package)
        except SchemaError as exc:
            raise HarborAdapterError(str(exc)) from exc
        evaluator = self.evaluator
        eval_config = EvaluationConfig(
            work_dir=work_dir,
            evaluation_level=unit.evaluation.level,
            huggingface_mirror=config.huggingface_mirror,
            models_dir=config.models_dir,
            datasets_dir=config.datasets_dir,
            keep_artifacts=True,
        )
        run = evaluator._prepare_run(package, unit.evaluation, eval_config)
        # Images are shared across tasks: reuse if present locally, otherwise pull the
        # task's digest-pinned reference on demand. Harbor uses the same reference.
        artifact = evaluator.runtime.ensure_environment(image)
        live_log_path = run_log.prepare_log_path if run_log is not None else None
        result = evaluator._run_prepare(
            package, unit.evaluation, run, eval_config, artifact, live_log_path=live_log_path
        )
        if result is not None and result.returncode != 0:
            tail = "\n".join(result.stderr.strip().splitlines()[-20:])
            raise HarborAdapterError(
                f"task {package.task_id!r}: prepare failed with exit {result.returncode}"
                + (f"\n{tail}" if tail else "")
            )
        # The activate hook is no longer baked into the image: write it next to the env file
        # prepare.sh produced, in the prepared directory the container mounts. The agent's and
        # verifier's `bash -c` commands source it via BASH_ENV=ACTIVATE_HOOK; the content's single
        # source is runtimes.base.AUTORLBENCH_ACTIVATE_BODY.
        if run.prepared is not None:
            hook_path = Path(run.prepared) / "autorlbench-activate.sh"
            write_text(hook_path, "#!/usr/bin/env sh\n" + AUTORLBENCH_ACTIVATE_BODY)
            # A rerun script may exec this hook directly rather than only source it, and
            # write_text lands 0644; exec on that reports Permission denied and the whole
            # rerun exits 127. The shared prepared directory means one wrong-mode write breaks
            # every later trial's verifier on the same filesystem.
            hook_path.chmod(0o755)
        return dataclasses.replace(
            unit,
            workspace=run.workspace,
            prepared=run.prepared,
            environment=run.environment,
        )


class HarborShell:
    """prepare, then launch an interactive shell via docker run -it.

    Sets up exactly the same environment as the agent phase of harbor-evaluate, but hands over an
    interactive shell instead of starting Harbor and the agent. Stages with HarborPreparer
    and converts the same mounts and env as HarborRunner._mounts() and HarborTaskMaterializer._write_task_config()
    into docker run arguments.

    The workspace staging result is recorded in state_file and reused on the next launch
    without --force-prepare, so a 16GB+ prepare does not run every time.
    """

    _STATE_FILE = "autorlbench-shell.json"
    _STATE_VERSION = 2

    def __init__(self, preparer: Optional[HarborPreparer] = None) -> None:
        self.preparer = preparer or HarborPreparer()

    @classmethod
    def default_workspace_dir(
        cls, task_root: Path, evaluation_level: str,
        parent: Path = Path("outputs/harbor-shell"),
    ) -> Path:
        """Reuse a host-recorded session without exposing a reversible task hash."""
        task_root = task_root.resolve()
        parent = validate_staging_parent(parent, (task_root.name,))
        for state_path in sorted(parent.glob(f"session-*/{cls._STATE_FILE}")):
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(state, dict) and (
                state.get("version") == cls._STATE_VERSION
                and state.get("task_root") == str(task_root)
                and state.get("evaluation_level") == evaluation_level
            ):
                return validate_staging_parent(state_path.parent, (task_root.name,))
        return parent / f"session-{uuid.uuid4().hex}"

    @staticmethod
    def _check_reused_inputs(workspace: Path, prepared: Path | None) -> None:
        roots = (workspace,) if prepared is None else (workspace, prepared)
        def fail(error: OSError) -> None:
            raise error
        for root in roots:
            for directory, dirs, files in os.walk(root, followlinks=False, onerror=fail):
                for name in dirs + files:
                    path = Path(directory) / name
                    if name in runtime_inputs.PRIVATE_NAMES or runtime_inputs.is_private_runtime_artifact(path):
                        raise ValueError("reused shell inputs contain private or derived artifacts; use --force-prepare")
                    if path.is_symlink():
                        if not any(path.resolve().is_relative_to(allowed) for allowed in roots):
                            raise ValueError("reused shell symlink escapes exported inputs; use --force-prepare")
                    elif not path.is_file() and not path.is_dir():
                        raise ValueError("reused shell inputs contain a special file; use --force-prepare")

    def shell(
        self,
        task_root: str | Path,
        config: HarborEvaluationConfig,
        workspace_dir: Path,
        *,
        shell_cmd: str = "bash",
        force_prepare: bool = False,
        gpus: Optional[str] = None,
        shm_size: Optional[str] = None,
        extra_docker_args: Sequence[str] = (),
    ) -> None:
        """prepare and exec into docker run -it. Does not return, since os.execvp replaces the process."""
        package = load_valid_package(task_root)
        evaluation = select_evaluation(package, config.evaluation_level)
        unit = HarborTaskUnit(
            package=package,
            evaluation=evaluation,
            workspace_before_hash="",
        )

        workspace_dir = validate_staging_parent(workspace_dir, (package.task_id,))
        state_path = workspace_dir / self._STATE_FILE

        if not force_prepare and state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if not isinstance(state, dict) or any(
                state.get(key) != value for key, value in {
                    "version": self._STATE_VERSION,
                    "task_id": package.task_id,
                    "task_root": str(package.paths.root.resolve()),
                    "evaluation_level": evaluation.level,
                }.items()
            ):
                raise ValueError("shell state belongs to another task or isolation version; use --force-prepare")
            restored = {}
            for key in ("workspace", "prepared"):
                value = state.get(key)
                if key == "prepared" and value is None:
                    restored[key] = None
                    continue
                if not isinstance(value, str):
                    raise ValueError("invalid shell state; use --force-prepare")
                path = validate_staging_parent(Path(value), (package.task_id,))
                if not path.is_dir() or path == workspace_dir or not path.is_relative_to(workspace_dir):
                    raise ValueError("shell inputs must stay inside their staging directory; use --force-prepare")
                restored[key] = path
            if restored["prepared"] is not None and (
                restored["prepared"].is_relative_to(restored["workspace"])
                or restored["workspace"].is_relative_to(restored["prepared"])
            ):
                raise ValueError("shell workspace and prepared inputs must not overlap")
            self._check_reused_inputs(restored["workspace"], restored["prepared"])
            unit = dataclasses.replace(
                unit,
                workspace=restored["workspace"],
                prepared=restored["prepared"],
            )
            print(
                f"[autorlbench] Reusing staged workspace at {unit.workspace}",
                file=sys.stderr,
                flush=True,
            )
        else:
            ensure_dir(workspace_dir)
            unit = self.preparer.prepare(unit, workspace_dir, config)
            state_data: Dict[str, Any] = {
                "version": self._STATE_VERSION,
                "task_id": package.task_id,
                "task_root": str(package.paths.root.resolve()),
                "evaluation_level": evaluation.level,
                "workspace": str(unit.workspace),
                "prepared": str(unit.prepared) if unit.prepared else None,
                "environment": str(unit.environment) if unit.environment else None,
            }
            write_text(state_path, json.dumps(state_data, indent=2, ensure_ascii=False))

        image = HarborTaskMaterializer._docker_image(package)
        argv = self._build_docker_argv(
            unit,
            package,
            config,
            image,
            shell_cmd,
            gpus=gpus,
            shm_size=shm_size,
            extra_docker_args=extra_docker_args,
        )
        print(f"[autorlbench] Entering container: {shlex.join(argv)}", file=sys.stderr, flush=True)
        os.execvp(argv[0], argv)

    def _build_docker_argv(
        self,
        unit: HarborTaskUnit,
        package: TaskPackage,
        config: HarborEvaluationConfig,
        image: str,
        shell_cmd: str,
        *,
        gpus: Optional[str],
        shm_size: Optional[str],
        extra_docker_args: Sequence[str],
    ) -> list[str]:
        if extra_docker_args:
            raise ValueError(
                "extra Docker arguments can override the managed agent isolation policy"
            )
        argv = [
            "docker", "run", "--rm", "-it", "--network=none",
            "--cap-drop=NET_ADMIN", "--cap-drop=NET_RAW",
            "--security-opt=no-new-privileges:true",
        ]

        # GPU reservation and shm_size follow the task's environment.gpus declaration. Explicit
        # arguments win; without one, both depend on whether the task declares GPUs at all.
        task_gpus = package.environment.gpus
        effective_gpus = gpus if gpus is not None else (str(task_gpus) if task_gpus else None)
        effective_shm = shm_size if shm_size is not None else (DEFAULT_SHM_SIZE if task_gpus else None)
        if effective_gpus:
            argv.extend(["--gpus", effective_gpus])
        if effective_shm:
            argv.extend(["--shm-size", effective_shm])

        # workspace is writable; everything else is read-only, same policy as harbor-evaluate.
        # The task's environment/ is not mounted here either: this is an agent-facing
        # container, and that tree describes the staged defect (see the environment note
        # above the materializer).
        assert unit.workspace is not None
        workspace = validate_staging_parent(Path(unit.workspace), (package.task_id,))
        argv.extend(["-v", f"{workspace}:/workspace"])
        if unit.prepared is not None and Path(unit.prepared).is_dir():
            prepared = validate_staging_parent(Path(unit.prepared), (package.task_id,))
            argv.extend(["-v", f"{prepared}:{PREPARED_DIR}:ro"])

        argv.extend(["-w", "/workspace"])

        # Same setup as agent_env in _write_task_config(). AUTORLBENCH_RESULTS points to a
        # writable location under /workspace (/logs/artifacts does not exist).
        # AUTORLBENCH_TASK_ID is a neutral placeholder for the same reason as there:
        # task ids often spell out the diagnosis.
        env: Dict[str, str] = {
            "AUTORLBENCH_TASK_ID": "task",
            "AUTORLBENCH_EVALUATION_LEVEL": unit.evaluation.level,
            "AUTORLBENCH_WORKSPACE": "/workspace",
            "AUTORLBENCH_RESULTS": "/workspace/autorlbench-results",
            "AUTORLBENCH_TASK_ROOT": "/workspace",
            "AUTORLBENCH_STAGE": "agent",
            "AUTORLBENCH_PREPARED": PREPARED_DIR,
            "AUTORLBENCH_MODELS": "",
            "AUTORLBENCH_DATASETS": "",
            "AUTORLBENCH_ENVIRONMENT": "",
            "BASH_ENV": ACTIVATE_HOOK,
            **OFFLINE_ENV,
            # Override with task-declared env (CUDA_VISIBLE_DEVICES, etc.).
            **package.environment.env,
        }
        for key, value in env.items():
            argv.extend(["-e", f"{key}={value}"])

        argv.extend(extra_docker_args)
        argv.append(image)
        # The same pre-agent gate as Harbor's healthcheck. It runs before the
        # interactive shell, even when that shell does not load BASH_ENV.
        argv.extend(["sh", "-c", _agent_isolation_command() + " && exec " + shlex.quote(shell_cmd)])
        return argv


class HarborEvaluator:
    """AutoRLBench's Harbor execution entry point, alongside TaskEvaluator."""

    def __init__(
        self,
        materializer: Optional[HarborTaskMaterializer] = None,
        runner: Optional[HarborRunner] = None,
        result_mapper: Optional[HarborResultMapper] = None,
        preparer: Optional[HarborPreparer] = None,
    ) -> None:
        self.preparer = preparer or HarborPreparer()
        self.materializer = materializer or HarborTaskMaterializer()
        self.runner = runner or HarborRunner()
        self.result_mapper = result_mapper or HarborResultMapper()

    def evaluate(
        self,
        task_roots: str | Path | Sequence[str | Path],
        config: Optional[HarborEvaluationConfig] = None,
        strict: bool = True,
    ) -> HarborEvaluationReport:
        """Per task: prepare, materialize, one Harbor job; finally merge into one report.

        Each task gets its own job because Harbor mounts are job-level, while the prepared directory
        is per task. A task whose prepare fails is just missing from the report and does not hold back the rest.
        """
        config = config or HarborEvaluationConfig()
        units = [
            self._load_unit(task_root, config.evaluation_level, strict)
            for task_root in self._normalize_task_roots(task_roots)
        ]
        # Same-named tasks would overwrite each other's reports even in separate jobs, so reject the whole batch up front.
        self.materializer._reject_duplicate_task_names(units)
        batch = len(units) > 1
        reports: list[HarborEvaluationReport] = []
        errors: list[str] = []
        for unit in units:
            try:
                reports.append(self._evaluate_unit(unit, config, batch))
            except HarborAdapterError as exc:
                if not batch:
                    raise
                errors.append(f"{unit.package.task_id}: {exc}")
                print(f"[autorlbench] {unit.package.task_id} skipped: {exc}", file=sys.stderr)
        if not reports:
            raise HarborAdapterError("; ".join(errors) or "no task was evaluated")
        return self._merge_reports(units, reports, config)

    def _evaluate_unit(
        self,
        unit: HarborTaskUnit,
        config: HarborEvaluationConfig,
        batch: bool,
    ) -> HarborEvaluationReport:
        task_id = unit.package.task_id
        agent, model = harbor_run_label(config.harbor_args)
        run_log = HarborRunLog.create(task_id, agent, model, config.output_root)
        run_log.write_command(config.invocation_argv, Path.cwd().resolve())
        root = self._make_run_dir([unit], config.temp_dir)
        try:
            run_log.log(
                f"{task_id}: prepare running, live log: {run_log.prepare_log_path}"
            )
            unit = self.preparer.prepare(
                unit, ensure_dir(root / "prep"), config, run_log=run_log
            )
            prepared = self.materializer.materialize([unit], root / "harbor", config)
            run = self.runner.run(
                prepared,
                config,
                job_name_suffix=unit.dir_name if batch else None,
                run_log=run_log,
            )
            run_log.write_harbor_command(
                run.command.argv, Path(run.command.cwd or Path.cwd())
            )
            # The job directory is already inside the run log directory unless a user
            # -c config placed it elsewhere; the link is only the fallback pointer.
            if not run.job_dir.resolve().is_relative_to(run_log.root):
                run_log.link_job_dir(run.job_dir)
            run_log.log(f"{task_id}: reading Harbor results from {run.job_dir}")
            report = self.result_mapper.map(prepared, run, config)
            run_log.capture_report(report.to_dict())
            run_log.finish(report.passed, report.score, len(report.trials))
            return report
        except Exception as exc:
            run_log.error(f"{task_id}: {type(exc).__name__}: {exc}")
            raise
        finally:
            # Harbor's job directory (now inside the run log directory) and the run log itself
            # are outside this staging root; only prepare outputs and temporary tasks are cleaned up.
            shutil.rmtree(root, ignore_errors=True)

    @staticmethod
    def _merge_reports(
        units: Sequence[HarborTaskUnit],
        reports: Sequence[HarborEvaluationReport],
        config: HarborEvaluationConfig,
    ) -> HarborEvaluationReport:
        if len(units) == 1:
            return reports[0]
        last = reports[-1]
        return HarborEvaluationReport(
            task_ids=[unit.package.task_id for unit in units],
            evaluation_level=config.evaluation_level,
            trials=[trial for report in reports for trial in report.trials],
            report_dir=last.report_dir,
            command=last.command,
        )

    @staticmethod
    def _normalize_task_roots(
        task_roots: str | Path | Sequence[str | Path],
    ) -> list[Path]:
        if isinstance(task_roots, (str, Path)):
            return [Path(task_roots)]
        roots = [Path(task_root) for task_root in task_roots]
        if not roots:
            raise HarborAdapterError("at least one task root is required")
        return roots

    def _load_unit(
        self,
        task_root: str | Path,
        evaluation_level: str,
        strict: bool,
    ) -> HarborTaskUnit:
        package = load_valid_package(task_root, strict=strict)
        evaluation = select_evaluation(package, evaluation_level)
        return HarborTaskUnit(
            package=package,
            evaluation=evaluation,
            workspace_before_hash=tree_digest(package.paths.workspace),
        )

    @staticmethod
    def _make_run_dir(
        units: Sequence[HarborTaskUnit],
        temp_dir: Optional[Path] = None,
    ) -> Path:
        if len(units) == 1:
            unit = units[0]
            # Bind sources are visible in /proc/mounts. A random identity cannot
            # be reversed using the small public catalog of benchmark task ids.
            prefix = f"autorlbench-harbor-{unit.opaque_id}-{unit.evaluation.level}-"
        else:
            # Batch runs carry no single task id; the mapping back lives in the report.
            prefix = f"autorlbench-harbor-batch-{len(units)}-"
        parent = validate_staging_parent(
            Path(temp_dir) if temp_dir is not None else Path(tempfile.gettempdir()),
            [unit.package.task_id for unit in units],
        )
        ensure_dir(parent)
        return Path(
            tempfile.mkdtemp(
                prefix=prefix,
                dir=None if parent is None else str(parent),
            )
        ).resolve()


__all__ = [
    "HarborAdapterError",
    "HarborEvaluationConfig",
    "HarborEvaluationReport",
    "HarborEvaluator",
    "HarborPreparer",
    "HarborResultMapper",
    "HarborRun",
    "HarborRunner",
    "HarborShell",
    "HarborTaskMaterializer",
    "HarborTaskUnit",
    "PreparedHarborTask",
]

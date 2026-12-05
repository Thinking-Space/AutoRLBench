from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from autorlbench.cli import build_parser, expand_task_roots, main as cli_main
from autorlbench.core.harbor_types import (
    HarborEvaluationConfig,
    HarborEvaluationReport,
    HarborRun,
    HarborTaskUnit,
    PreparedHarborTask,
    harbor_run_label,
)
from autorlbench.core.types import (
    DATASETS_DIR,
    MODELS_DIR,
    PREPARED_DIR,
    AUTORLBENCH_ENVIRONMENT_DIR,
    CommandResult,
    EnvironmentImage,
)
from autorlbench.evaluation.harbor_evaluator import (
    ACTIVATE_HOOK,
    HarborAdapterError,
    HarborEvaluator,
    HarborPreparer,
    HarborResultMapper,
    HarborRunner,
    HarborShell,
    HarborTaskMaterializer,
)
from autorlbench.evaluation.run_log import HarborRunLog
from autorlbench.tasks import load_task_package


# A digest-pinned reference from the ENVIRONMENTS.md table, plus its stack label.
FIXTURE_REF = (
    "verlai/verl:vllm024.dev2"
    "@sha256:b867883b0dd011363e69ab2ab344922a28c5bd0409e2a324e3ee70fb27ca7543"
)
FIXTURE_IMAGE = "verl-vllm0.24.0-torch2.11.0-flashattn2.8.3-cu130-py3.12"

METADATA = f"""title = "Harbor fixture"
license = "MIT"
created_date = "2026-09-13"
type = "environment"
domain = "rl"

[submitter]
name = "test"

[model]
name = "Qwen2.5-1.5B"

[dataset]
name = "taco"

[outcome]
failure_type = "test"
failure_reason = "test"

[training]
framework = "verl"
algo = "grpo"
script = "train.sh"

[environment]
image = "{FIXTURE_REF}"
image_stack = "verl-vllm0.24.0-torch2.11.0-flashattn2.8.3-cu130-py3.12"
gpus = 1

[environment.env]
TASK_FLAG = "on"
"""


def create_task(root: Path, name: str = "harbor_fixture") -> Path:
    """A minimal task with issue / solution evaluations, prepare.sh, and a real image."""
    task = root / name
    (task / "workspace" / "pkg").mkdir(parents=True)
    (task / "workspace" / "train.sh").write_text(
        "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
    )
    (task / "workspace" / "pkg" / "code.py").write_text("x = 1\n", encoding="utf-8")
    (task / "environment").mkdir()
    (task / "environment" / "prepare.sh").write_text(
        "#!/usr/bin/env bash\necho KEY=1 >> \"$AUTORLBENCH_PREPARED/env\"\n",
        encoding="utf-8",
    )
    for level in ("issue", "solution"):
        evaluation = task / "evaluations" / level
        (evaluation / "verifier").mkdir(parents=True)
        (evaluation / "instruction.md").write_text(f"{level} instruction\n", encoding="utf-8")
        (evaluation / "verifier" / "test.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
        )
        if level == "issue":
            (evaluation / "oracle.md").write_text("answer\n", encoding="utf-8")
            from test_issue_judge import make_spec
            (evaluation / "ground_truth.json").write_text(json.dumps(make_spec(name)))
        else:
            (evaluation / "oracle").mkdir()
            (evaluation / "oracle" / "fix.diff").write_text("diff\n", encoding="utf-8")
    (task / "task.toml").write_text(METADATA, encoding="utf-8")
    return task


def _fixture_with_gpus(root: Path, name: str, gpus: int | None) -> Path:
    """A copy of the fixture task with a different (or absent) environment.gpus value."""
    task = create_task(root, name)
    metadata = METADATA
    if gpus is None:
        metadata = metadata.replace("\ngpus = 1\n", "\n")
    else:
        metadata = metadata.replace("gpus = 1", f"gpus = {gpus}")
    (task / "task.toml").write_text(metadata, encoding="utf-8")
    return task


class FixtureTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.task_root = create_task(self.root)
        self.package = load_task_package(self.task_root)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def other_package(self, name: str = "harbor_fixture_copy"):
        return load_task_package(create_task(self.root, name))


def make_unit(package, level: str, workspace_before_hash: str = "before", **kwargs) -> HarborTaskUnit:
    return HarborTaskUnit(
        package=package,
        evaluation=package.paths.evaluations[level],
        workspace_before_hash=workspace_before_hash,
        **kwargs,
    )


class HarborTaskMaterializerTests(FixtureTestCase):
    def materialize(self, level: str = "solution", config=None, **unit_kwargs) -> Path:
        unit = make_unit(self.package, level, **unit_kwargs)
        prepared = HarborTaskMaterializer().materialize(
            [unit],
            self.root / f"out-{level}-{len(list(self.root.iterdir()))}",
            config or HarborEvaluationConfig(evaluation_level=level),
        )
        return prepared.task_dir(unit)

    def toml(self, task_dir: Path) -> str:
        return (task_dir / "task.toml").read_text(encoding="utf-8")

    def test_only_selected_evaluation_is_materialized(self):
        task_dir = self.materialize("issue")

        self.assertTrue((task_dir / "tests" / "oracle.md").is_file())
        self.assertTrue((task_dir / "tests" / "ground_truth.json").is_file())
        self.assertTrue((task_dir / "tests" / "issue_eval" / "runner.py").is_file())
        self.assertFalse((task_dir / "environment" / "ground_truth.json").exists())
        self.assertFalse((task_dir / "tests" / "oracle").exists())
        self.assertEqual(
            (task_dir / "instruction.md").read_text(encoding="utf-8"),
            "issue instruction\n",
        )
        self.assertIn('AUTORLBENCH_ORACLE = "/tests/oracle.md"', self.toml(task_dir))
        self.assertIn('AUTORLBENCH_GROUND_TRUTH = "/tests/ground_truth.json"', self.toml(task_dir))
        self.assertIn('AUTORLBENCH_ISSUE_CACHE = "/logs/verifier/issue-cache"', self.toml(task_dir))
        self.assertIn('AUTORLBENCH_ISSUE_VOTES = "3"', self.toml(task_dir))
        agent_config = self.toml(task_dir).split('[environment.env]', 1)[1].split('[verifier.env]', 1)[0]
        self.assertNotIn('AUTORLBENCH_GROUND_TRUTH', agent_config)
        self.assertNotIn('AUTORLBENCH_ISSUE_EVALUATOR', agent_config)

    def test_structured_issue_model_and_vote_options_reach_only_verifier(self):
        task_dir = self.materialize("issue", HarborEvaluationConfig(
            evaluation_level="issue", judge_model="mechanism-model", extract_model="entity-model",
            issue_votes=1, judge_timeout_s=45))
        text = self.toml(task_dir)
        for setting in ('AUTORLBENCH_JUDGE_MODEL = "mechanism-model"',
                        'AUTORLBENCH_EXTRACT_MODEL = "entity-model"',
                        'AUTORLBENCH_ISSUE_VOTES = "1"',
                        'AUTORLBENCH_JUDGE_TIMEOUT_S = "45"'):
            self.assertIn(setting, text.split('[verifier.env]', 1)[1])
        self.assertIn('rm -rf -- /logs/verifier/issue-cache', (task_dir/'tests/test.sh').read_text())

    def test_task_uses_the_prebuilt_image_and_ships_no_dockerfile(self):
        task_dir = self.materialize()

        self.assertIn(
            f'docker_image = "{EnvironmentImage(FIXTURE_REF).tag}"', self.toml(task_dir)
        )
        self.assertIn('workdir = "/workspace"', self.toml(task_dir))
        self.assertFalse((task_dir / "environment" / "Dockerfile").exists())
        self.assertFalse((task_dir / "tests" / "Dockerfile").exists())

    def test_environment_directory_is_the_workspace_to_upload(self):
        task_dir = self.materialize()
        environment = task_dir / "environment"

        self.assertTrue((environment / "pkg" / "code.py").is_file())
        self.assertTrue((environment / "train.sh").is_file())
        # Hidden files and prepare.sh stay out of the agent's workspace.
        self.assertFalse((environment / "oracle").exists())
        self.assertFalse((environment / "verifier").exists())
        self.assertFalse((environment / "prepare.sh").exists())
        self.assertTrue((task_dir / "tests" / "oracle" / "fix.diff").is_file())
        self.assertTrue((task_dir / "tests" / "verifier" / "test.sh").is_file())

    def test_staged_workspace_wins_over_the_task_workspace(self):
        staged = self.root / "staged"
        (staged / "weights").mkdir(parents=True)
        (staged / "weights" / "model.bin").write_text("w", encoding="utf-8")

        task_dir = self.materialize(workspace=staged, prepared=self.root / "prep")

        uploaded = task_dir / "environment" / "weights" / "model.bin"
        self.assertTrue(uploaded.is_file())
        # Hard links: tens of GB of weights are not duplicated on disk.
        self.assertEqual(
            uploaded.stat().st_ino, (staged / "weights" / "model.bin").stat().st_ino
        )
        self.assertFalse((task_dir / "environment" / "pkg").exists())

    def test_empty_workspace_still_uploads(self):
        staged = self.root / "empty"
        staged.mkdir()

        task_dir = self.materialize(workspace=staged)

        self.assertTrue(any((task_dir / "environment").iterdir()))

    def test_workspace_with_a_dockerfile_is_rejected(self):
        staged = self.root / "with-dockerfile"
        staged.mkdir()
        (staged / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")

        with self.assertRaisesRegex(HarborAdapterError, "prebuilt image"):
            self.materialize(workspace=staged)

    def test_verifier_uses_a_separate_container(self):
        task_dir = self.materialize()
        task_toml = self.toml(task_dir)

        self.assertIn('environment_mode = "separate"', task_toml)
        self.assertIn('artifacts = [{ source = "/workspace" }, { source = "/autorlbench/prepared" }]', task_toml)
        self.assertIn('[verifier.environment]', task_toml)
        self.assertNotIn("AUTORLBENCH_ORACLE", task_toml.split("[verifier.env]")[0])
        compose = (task_dir / "tests" / "docker-compose.yaml").read_text()
        # Harbor uploads/chmods tests itself in the separate verifier. A read-only
        # mount here prevents that upload and is not needed for agent isolation.
        self.assertNotIn("target: /tests", compose)
        self.assertTrue((task_dir / "tests" / "autorlbench-rerun.json").is_file())
        self.assertNotIn("volumes:", compose)
        self.assertIn("driver: nvidia", compose)
        self.assertIn("working_dir: /workspace", compose)
        self.assertIn("cap_drop: [NET_ADMIN, NET_RAW]", compose)
        self.assertIn("no-new-privileges:true", compose)

    def test_runtime_names_do_not_disclose_task_identity(self):
        first = make_unit(self.package, "solution")
        second = make_unit(self.package, "solution")
        self.assertNotEqual(first.harbor_task_name, second.harbor_task_name)
        self.assertNotIn(self.package.task_id, first.harbor_task_name)
        task_dir = self.materialize()
        self.assertIn('description = "AutoRLBench task"', self.toml(task_dir))

    def test_workspace_transfer_preserves_inputs_for_separate_verification(self):
        artifacts = next(
            line for line in self.toml(self.materialize()).splitlines()
            if line.startswith("artifacts = ")
        )

        self.assertNotIn("exclude", artifacts)
        self.assertIn('source = "/autorlbench/prepared"', artifacts)

    def test_evaluation_solution_becomes_the_harbor_oracle_solution(self):
        solution = self.task_root / "evaluations" / "solution" / "solution"
        solution.mkdir()
        (solution / "solve.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
        (solution / "helper.py").write_text("", encoding="utf-8")

        task_dir = self.materialize()

        self.assertTrue((task_dir / "solution" / "helper.py").is_file())
        self.assertTrue(os.access(task_dir / "solution" / "solve.sh", os.X_OK))
        # Not in the workspace uploaded for the agent, nor in the verifier's tests/.
        self.assertFalse((task_dir / "environment" / "solution").exists())
        self.assertFalse((task_dir / "tests" / "solution").exists())

    def test_environment_start_timeout_grows_with_the_uploaded_workspace(self):
        staged = self.root / "big"
        staged.mkdir()
        with open(staged / "model.safetensors", "wb") as handle:
            handle.truncate(3 * (1 << 30))  # sparse file, does not really take 3GB

        small = self.toml(self.materialize())
        big = self.toml(self.materialize(workspace=staged))

        self.assertIn("build_timeout_sec = 1860", small)
        self.assertIn("build_timeout_sec = 1980", big)

    def test_no_solution_without_solve_script(self):
        self.assertFalse((self.materialize() / "solution").exists())

    def test_solution_timeout_covers_isolated_grading_without_a_training_spec(self):
        self.assertIn("timeout_sec = 1800", self.toml(self.materialize()))

    def test_isolated_grading_budgets_cover_all_fresh_passes(self):
        for name, seconds in (("qwen3vl_geo3k", 9000), ("swe_grader_silent_mislabel", 6600),
                              ("query_pool_gate_divergence", 6600)):
            with self.subTest(task=name):
                self.package = load_task_package(create_task(self.root, name))
                self.assertIn(f"timeout_sec = {seconds}", self.toml(self.materialize()))

    def test_both_stages_get_mount_paths_offline_switches_and_task_env(self):
        task_toml = self.toml(self.materialize())
        agent_env, verifier_env = task_toml.split("[environment.env]")[1].split(
            "[verifier.env]"
        )

        for section in (agent_env, verifier_env):
            self.assertIn(f'AUTORLBENCH_PREPARED = "{PREPARED_DIR}"', section)
            self.assertIn('AUTORLBENCH_MODELS = ""', section)
            self.assertIn('AUTORLBENCH_DATASETS = ""', section)
            # The task's environment/ describes the staged defect; the variable is pinned
            # empty because the harbor job mounts nothing at that path.
            self.assertIn('AUTORLBENCH_ENVIRONMENT = ""', section)
            self.assertIn(f'BASH_ENV = "{ACTIVATE_HOOK}"', section)
            self.assertIn('HF_HUB_OFFLINE = "1"', section)
            self.assertIn('WANDB_MODE = "offline"', section)
            # Task-declared env reaches both stages.
            self.assertIn('TASK_FLAG = "on"', section)
        self.assertIn('AUTORLBENCH_STAGE = "agent"', agent_env)
        self.assertIn('AUTORLBENCH_STAGE = "verifier"', verifier_env)

    def test_agent_stage_does_not_see_the_task_id(self):
        # Task ids often spell out the diagnosis (e.g. "context_parallel_oom"); the agent must
        # not be able to printenv its way to the answer. The verifier keeps the real id.
        task_toml = self.toml(self.materialize())
        agent_env, verifier_env = task_toml.split("[environment.env]")[1].split(
            "[verifier.env]"
        )

        self.assertIn('AUTORLBENCH_TASK_ID = "task"', agent_env)
        self.assertNotIn("harbor_fixture", agent_env)
        self.assertIn(
            f'AUTORLBENCH_TASK_ID = "{self.package.task_id}"', verifier_env
        )

    def test_no_gpu_option_is_written(self):
        # Harbor's docker environment does not support GPUs; declaring gpus makes trial initialization fail.
        self.assertNotIn("gpus", self.toml(self.materialize()))

    def test_wrapper_keeps_training_imports_out_of_grader_and_requires_receipt(self):
        task_dir = self.materialize()
        wrapper = (task_dir / "tests" / "test.sh").read_text(encoding="utf-8")

        self.assertNotIn(f". {ACTIVATE_HOOK}", wrapper)
        self.assertIn("unset BASH_ENV ENV PYTHONPATH PYTHONHOME PYTHONUSERBASE", wrapper)
        self.assertIn("isolated rerun receipt missing", wrapper)
        self.assertIn("cd /tests", wrapper)
        self.assertIn("autorlbench-result.json", wrapper)
        self.assertIn("/logs/verifier/reward.txt", wrapper)

    def run_wrapper(self, verifier_body, prior_result=None):
        root = self.root / "wrapper-runtime"
        if root.exists():
            shutil.rmtree(root)
        tests, logs, results, workspace = [root / name for name in ("tests", "logs", "results", "workspace")]
        for path in (tests, logs, results, workspace):
            path.mkdir(parents=True)
        (tests / "test.sh").write_text(verifier_body)
        if prior_result is not None:
            (results / "result.json").write_text(json.dumps(prior_result))
        wrapper = HarborTaskMaterializer._verifier_wrapper(None)
        wrapper = wrapper.replace("cd /tests", "cd " + str(tests)).replace("/logs/verifier", str(logs))
        env = {**os.environ, "AUTORLBENCH_EVALUATION_LEVEL": "issue", "AUTORLBENCH_WORKSPACE": str(workspace),
               "AUTORLBENCH_RESULTS": str(results), "AUTORLBENCH_VERIFIER": str(tests), "AUTORLBENCH_RERUN_EXIT_CODE": "0"}
        completed = subprocess.run(["bash", "-c", wrapper], env=env, capture_output=True, text=True, timeout=10)
        result = json.loads((results / "result.json").read_text()) if (results / "result.json").exists() else None
        return completed, (logs / "reward.txt").read_text().strip(), result

    def test_verifier_failure_revokes_fresh_success_and_stale_success(self):
        for script in ("exit 9\n", "echo '{\"passed\": true, \"score\": 1}' > \"$AUTORLBENCH_RESULTS/result.json\"\nexit 9\n"):
            with self.subTest(script=script):
                completed, reward, result = self.run_wrapper(script, prior_result={"passed": True, "score": 1})
                self.assertEqual(completed.returncode, 9, completed.stderr)
                self.assertEqual(reward, "0")
                self.assertFalse(result["passed"])
                self.assertEqual(result["score"], 0)
                self.assertTrue(result["metrics"]["infrastructure_errors"])

    def test_reward_uses_top_level_score_and_rejects_missing_fresh_result(self):
        completed, reward, _ = self.run_wrapper("echo '{\"passed\": true, \"score\": 0.25, \"metrics\": {\"score\": 1}}' > \"$AUTORLBENCH_RESULTS/result.json\"\n")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(reward, "0.25")
        completed, reward, result = self.run_wrapper("exit 0\n", prior_result={"passed": True, "score": 1})
        self.assertEqual(completed.returncode, 96)
        self.assertEqual(reward, "0")
        self.assertTrue(result["metrics"]["infrastructure_errors"])

    def test_successful_exit_with_invalid_score_is_infrastructure_failure(self):
        for value in ("null", "[]", '{"score": -1}', '{"score": 2}', '{"score": NaN}', '{"score": true}', '{"score": "1"}'):
            with self.subTest(value=value):
                script = "printf '%s' '" + value + "' > \"$AUTORLBENCH_RESULTS/result.json\"\n"
                completed, reward, result = self.run_wrapper(script)
                self.assertEqual(completed.returncode, 96, completed.stderr)
                self.assertEqual(reward, "0")
                self.assertEqual(result["score"], 0)
                self.assertFalse(result["passed"])
                self.assertTrue(result["metrics"]["infrastructure_errors"])

    def test_training_command_is_private_host_control_not_verifier_shell(self):
        (self.task_root / "run_spec.json").write_text(json.dumps({
            "schema_version": 1, "command": "bash submitted_training.sh", "timeout_s": 15,
        }))
        task_dir = self.materialize()
        wrapper = (task_dir / "tests/test.sh").read_text()
        self.assertNotIn("submitted_training.sh", wrapper)
        control = json.loads((task_dir / "tests/autorlbench-rerun.json").read_text())
        self.assertEqual(control["spec"]["command"], "bash submitted_training.sh")
        self.assertTrue((task_dir / "tests/graded_code.py").is_file())

    def test_solution_grader_helpers_are_private_and_all_tasks_are_admitted(self):
        task_dir = self.materialize()
        self.assertTrue((task_dir / "tests/isolated_worker.py").is_file())
        self.assertFalse((task_dir / "environment/isolated_worker.py").exists())
        catalog = Path(__file__).resolve().parents[1] / "tasks"
        tasks = sorted(catalog.glob("*/*/evaluations/solution"))
        self.assertGreater(len(tasks), 7)
        for solution in tasks:
            with self.subTest(task=solution.parents[1].name):
                HarborEvaluator()._load_unit(solution.parents[1], "solution", True)

    def test_each_task_gets_its_own_directory_under_one_batch(self):
        units = [
            make_unit(self.package, "solution"),
            make_unit(self.other_package(), "solution"),
        ]

        prepared = HarborTaskMaterializer().materialize(
            units, self.root / "batch", HarborEvaluationConfig()
        )

        self.assertEqual(prepared.tasks_dir, (self.root / "batch" / "tasks").resolve())
        self.assertEqual(
            {path.name for path in prepared.tasks_dir.iterdir()},
            {unit.dir_name for unit in units},
        )

    def test_duplicate_task_names_are_rejected(self):
        units = [make_unit(self.package, "solution")] * 2

        with self.assertRaisesRegex(HarborAdapterError, "duplicate Harbor task name"):
            HarborTaskMaterializer().materialize(
                units, self.root / "duplicate", HarborEvaluationConfig()
            )

    def test_common_agent_and_verifier_settings_enter_task_config(self):
        task_toml = self.toml(
            self.materialize(
                config=HarborEvaluationConfig(
                    judge_model="judge-model",
                    agent_network="no-network",
                    verifier_network="public",
                )
            )
        )

        self.assertIn('AUTORLBENCH_JUDGE_MODEL = "judge-model"', task_toml)
        self.assertIn("${OPENAI_BASE_URL:-https://api.openai.com/v1}", task_toml)
        self.assertIn("${OPENAI_API_KEY:-}", task_toml)
        self.assertIn('network_mode = "no-network"', task_toml)
        self.assertIn('network_mode = "public"', task_toml)

    def test_manifest_records_the_image(self):
        task_dir = self.materialize()
        manifest = json.loads(
            (task_dir / "adapter-manifest.json").read_text(encoding="utf-8")
        )

        self.assertEqual(manifest["docker_image"], EnvironmentImage(FIXTURE_REF).tag)
        self.assertEqual(manifest["verifier_mode"], "separate")
        self.assertNotIn("debian_mirror", manifest)


class HarborRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._fixture = tempfile.TemporaryDirectory()
        self.addCleanup(self._fixture.cleanup)
        self.package = load_task_package(create_task(Path(self._fixture.name)))

    def _prepared(self, root: Path, create: bool = True, **unit_kwargs) -> PreparedHarborTask:
        prepared = PreparedHarborTask(
            root=root,
            tasks_dir=root / "tasks",
            units=[make_unit(self.package, "solution", **unit_kwargs)],
        )
        if create:
            prepared.tasks_dir.mkdir(parents=True)
        return prepared

    def test_the_task_environment_is_never_mounted_into_the_job(self):
        # The harbor job's containers are the agent's sandbox (verifier runs shared).
        # environment/ carries prepare.sh, source_manifest.json and selection manifests
        # that describe the staged defect -- mounting it is answer leakage, and prepare
        # already ran before `harbor run`, so nothing at runtime needs it.
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            environment = root / "environment"
            environment.mkdir()
            prepared = self._prepared(
                root, environment=environment, prepared=str(root / "prepared")
            )
            config = HarborEvaluationConfig(
                models_dir=root / "models", datasets_dir=root / "datasets"
            )

            mounts = HarborRunner._mounts(prepared, config)

        targets = {mount["target"] for mount in mounts}
        self.assertNotIn(AUTORLBENCH_ENVIRONMENT_DIR, targets)
        self.assertEqual(targets, {PREPARED_DIR})
        for mount in mounts:
            self.assertTrue(mount["read_only"])

    @patch.object(HarborRunner, "_run_streaming")
    def test_runner_builds_a_secret_free_harbor_command(self, run_mock):
        run_mock.return_value.returncode = 0
        run_mock.return_value.stdout = "done"
        run_mock.return_value.stderr = ""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            prepared = self._prepared(root)
            config = HarborEvaluationConfig(
                harbor_command=("uv", "run", "harbor"),
                harbor_args=(
                    "--job-name",
                    "native-job",
                    "--jobs-dir",
                    str(root / "jobs"),
                    "--agent",
                    "codex",
                    "--model",
                    "gpt-test",
                    "--env",
                    "docker",
                    "--agent-kwarg",
                    "reasoning_effort=high",
                    "--n-concurrent",
                    "2",
                    "--agent-env",
                    "CUSTOM_TOKEN=raw-secret",
                ),
            )

            harbor_run = HarborRunner().run(prepared, config)

        argv = run_mock.call_args.args[0]
        self.assertEqual(argv[:4], ["uv", "run", "harbor", "run"])
        self.assertIn("--path", argv)
        self.assertEqual(argv[argv.index("--path") + 1], str(prepared.tasks_dir))
        self.assertIn("--jobs-dir", argv)
        self.assertIn("--model", argv)
        self.assertIn("reasoning_effort=high", argv)
        self.assertIn("--n-concurrent", argv)
        self.assertIn("CUSTOM_TOKEN=raw-secret", argv)
        self.assertNotIn("raw-secret", " ".join(harbor_run.command.argv))
        self.assertEqual(run_mock.call_args.args[1], Path.cwd())
        self.assertEqual(
            harbor_run.job_dir,
            (root / "jobs" / "native-job").resolve(),
        )

    def test_only_materialized_task_path_is_reserved(self):
        config = HarborEvaluationConfig(harbor_args=("--path", "other-task"))
        with tempfile.TemporaryDirectory() as temp_dir:
            prepared = self._prepared(Path(temp_dir), create=False)
            with self.assertRaisesRegex(ValueError, "task materializer"):
                HarborRunner().run(prepared, config)

    def test_job_configuration_cannot_replace_the_managed_sandbox(self):
        for flag in ("--config", "-c", "--extra-docker-compose", "--ek", "--environment-kwarg"):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "isolation policy"):
                HarborRunner._validate_harbor_args((flag, "override.yaml"))

    @patch.object(HarborRunner, "_run_streaming")
    def test_job_is_archived_only_after_the_runtime_finishes(self, run_mock):
        def execute(argv, cwd, **kwargs):
            runtime = Path(argv[argv.index("--jobs-dir") + 1]) / argv[argv.index("--job-name") + 1]
            self.assertNotIn(self.package.task_id, str(runtime))
            runtime.mkdir(parents=True)
            (runtime / "result.json").write_text('{"completed": true}')
            return MagicMock(returncode=0, stdout="", stderr="")
        run_mock.side_effect = execute
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive_parent = root / self.package.task_id
            prepared = self._prepared(root)
            result = HarborRunner().run(prepared, HarborEvaluationConfig(harbor_args=(
                "--jobs-dir", str(archive_parent), "--job-name", "named-result",
            )))
            self.assertTrue((result.job_dir / "result.json").is_file())
            mapping = json.loads((result.job_dir / "autorlbench-job-archive.json").read_text())
            self.assertEqual(mapping["archive_job_dir"], str(result.job_dir))
            self.assertFalse(Path(mapping["runtime_job_dir"]).exists())

    @patch.object(HarborRunner, "_run_streaming")
    def test_only_prepare_output_is_mounted_read_only(self, run_mock):
        run_mock.return_value.returncode = 0
        run_mock.return_value.stdout = ""
        run_mock.return_value.stderr = ""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            prepared = self._prepared(root, prepared=root / "prep")
            config = HarborEvaluationConfig(
                models_dir=root / "models", datasets_dir=root / "datasets"
            )

            HarborRunner().run(prepared, config)

        argv = run_mock.call_args.args[0]
        mounts = json.loads(argv[argv.index("--mounts-json") + 1])
        by_target = {mount["target"]: mount for mount in mounts}
        self.assertEqual(
            set(by_target),
            {PREPARED_DIR},
        )
        # The task's environment/ tree describes the staged defect; it must not be
        # among the job mounts even though the unit carries a staged copy.
        self.assertNotIn(AUTORLBENCH_ENVIRONMENT_DIR, by_target)
        self.assertEqual(by_target[PREPARED_DIR]["source"], str((root / "prep").resolve()))
        self.assertNotIn(MODELS_DIR, by_target)
        self.assertNotIn(DATASETS_DIR, by_target)
        for mount in mounts:
            self.assertEqual(mount["type"], "bind")
            self.assertTrue(mount["read_only"])

    @patch.object(HarborRunner, "_run_streaming")
    def test_staged_environment_never_reaches_the_job(self, run_mock):
        # The repo path spells out the task id, and /proc/mounts inside the container
        # shows bind-mount sources -- but the deeper problem is the content: the tree
        # describes the staged defect. Once HarborPreparer has staged environment/,
        # the harbor job still mounts nothing from it: not the staged copy, not the
        # repo path. Only TaskEvaluator's prepare container ever sees the tree.
        run_mock.return_value.returncode = 0
        run_mock.return_value.stdout = ""
        run_mock.return_value.stderr = ""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            prepared = self._prepared(root, environment=root / "env")

            HarborRunner().run(prepared, HarborEvaluationConfig())

        argv = run_mock.call_args.args[0]
        mounts = json.loads(argv[argv.index("--mounts-json") + 1])
        by_target = {mount["target"]: mount for mount in mounts}
        self.assertNotIn(AUTORLBENCH_ENVIRONMENT_DIR, by_target)
        self.assertNotIn(str((root / "env").resolve()), json.dumps(mounts))
        self.assertNotIn(
            str(self.package.paths.environment),
            json.dumps(mounts),
        )

    @patch.object(HarborRunner, "_run_streaming")
    def test_gpu_compose_is_synthesized_from_the_declared_count(self, run_mock):
        run_mock.return_value.returncode = 0
        run_mock.return_value.stdout = ""
        run_mock.return_value.stderr = ""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            prepared = self._prepared(root)
            HarborRunner().run(prepared, HarborEvaluationConfig())

            argv = run_mock.call_args.args[0]
            overlay = Path(argv[argv.index("--extra-docker-compose") + 1])
            # Written under prepared.root, which lives as long as the job; never in the
            # materialized task's environment/ (a compose file there stops the workspace upload).
            self.assertEqual(overlay.parent, Path(prepared.root).resolve())
            content = overlay.read_text(encoding="utf-8")

        self.assertIn("driver: nvidia", content)
        self.assertIn(f"count: {self.package.environment.gpus}", content)
        self.assertIn('shm_size: "16g"', content)

    @patch.object(HarborRunner, "_run_streaming")
    def test_cpu_tasks_get_the_overlay_but_no_gpu_reservation(self, run_mock):
        # The overlay is emitted for every task -- its working_dir is what makes
        # the /workspace workdir exist before Harbor's first exec (see
        # _render_compose_overlay). Only the device reservation is conditional.
        run_mock.return_value.returncode = 0
        run_mock.return_value.stdout = ""
        run_mock.return_value.stderr = ""
        cpu_package = load_task_package(
            _fixture_with_gpus(Path(self._fixture.name), "harbor_fixture_cpu", None)
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            prepared = PreparedHarborTask(
                root=root,
                tasks_dir=root / "tasks",
                units=[make_unit(cpu_package, "solution")],
            )
            HarborRunner().run(prepared, HarborEvaluationConfig())

            argv = run_mock.call_args.args[0]
            overlay = Path(argv[argv.index("--extra-docker-compose") + 1])
            content = overlay.read_text(encoding="utf-8")

        self.assertIn("working_dir: /workspace", content)
        self.assertNotIn("driver: nvidia", content)

    def test_user_mounts_are_rejected(self):
        for flag in ("--mounts", "--mounts-json", "--mounts-json=[]"):
            config = HarborEvaluationConfig(harbor_args=(flag, "[]"))
            with tempfile.TemporaryDirectory() as temp_dir:
                prepared = self._prepared(Path(temp_dir), create=False)
                with self.assertRaisesRegex(ValueError, "managed by AutoRLBench"):
                    HarborRunner().run(prepared, config)

    def test_retained_agents_cannot_overlap_verification(self):
        for flag in ("--stream", "--stream=true", "--no-delete"):
            with self.assertRaisesRegex(ValueError, "isolation policy"):
                HarborRunner._validate_harbor_args([flag])

    def test_a_job_holds_exactly_one_task(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            prepared = PreparedHarborTask(
                root=root,
                tasks_dir=root / "tasks",
                units=[make_unit(self.package, "solution"), make_unit(self.package, "issue")],
            )
            with self.assertRaisesRegex(HarborAdapterError, "one AutoRLBench task per job"):
                HarborRunner().run(prepared, HarborEvaluationConfig())

    def test_interactive_agent_container_hides_the_task_id(self):
        # Same neutralization as the materialized task.toml: the docker-native agent
        # container must not printenv its way to the answer either.
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            environment = root / "environment"
            environment.mkdir()
            prepared = self._prepared(
                root, workspace=str(root / "workspace"), environment=environment
            )
            unit = prepared.units[0]
            config = HarborEvaluationConfig(
                models_dir=root / "models", datasets_dir=root / "datasets"
            )

            argv = HarborShell()._build_docker_argv(
                unit,
                self.package,
                config,
                "verl:latest",
                "bash",
                gpus=None,
                shm_size=None,
                extra_docker_args=(),
            )

        flat = " ".join(argv)
        self.assertIn("AUTORLBENCH_TASK_ID=task", flat)
        self.assertIn("--network=none", argv)
        self.assertNotIn(self.package.task_id, flat)
        # Same contract for the environment tree: no bind mount, empty variable.
        self.assertNotIn(f":{AUTORLBENCH_ENVIRONMENT_DIR}", flat)
        self.assertIn("AUTORLBENCH_ENVIRONMENT= ", flat)
        self.assertNotIn(f"AUTORLBENCH_ENVIRONMENT={AUTORLBENCH_ENVIRONMENT_DIR}", flat)
        self.assertNotIn(f":{MODELS_DIR}", flat)
        self.assertNotIn(f":{DATASETS_DIR}", flat)
        self.assertIn("isolate_agent_filesystem", argv[-1])
        self.assertTrue(argv[-1].endswith(" && exec bash"))

    @patch.object(HarborRunner, "_run_streaming")
    def test_batch_suffix_keeps_user_job_names_apart(self, run_mock):
        run_mock.return_value.returncode = 0
        run_mock.return_value.stdout = ""
        run_mock.return_value.stderr = ""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            prepared = self._prepared(root)
            config = HarborEvaluationConfig(
                harbor_args=("--job-name", "night", "--jobs-dir", str(root / "jobs"))
            )

            harbor_run = HarborRunner().run(prepared, config, job_name_suffix="t1")

        argv = run_mock.call_args.args[0]
        self.assertNotIn("night-t1", argv)
        self.assertTrue(argv[argv.index("--job-name") + 1].startswith("job-"))
        self.assertEqual(argv.count("--job-name"), 1)
        self.assertEqual(harbor_run.job_dir, (root / "jobs" / "night-t1").resolve())

    @patch.object(HarborRunner, "_run_streaming")
    def test_the_job_directory_moves_into_the_run_log_directory(self, run_mock):
        run_mock.return_value.returncode = 0
        run_mock.return_value.stdout = ""
        run_mock.return_value.stderr = ""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            run_log = HarborRunLog.create("task", "codex", "gpt-5.5", root / "out")
            prepared = self._prepared(root)

            harbor_run = HarborRunner().run(prepared, HarborEvaluationConfig(), run_log=run_log)
            # harbor.log stays a sparse console mirror, so the run log points at Harbor's
            # own live progress file inside the job directory.
            run_log_text = (run_log.root / "run.log").read_text(encoding="utf-8")

        argv = run_mock.call_args.args[0]
        # Trial-level agent/verifier logs land next to prepare.log; the fixed job name is
        # collision-free because the run directory itself is timestamped.
        runtime_parent = (prepared.root / "runtime-jobs").resolve()
        self.assertEqual(argv[argv.index("--jobs-dir") + 1], str(runtime_parent))
        runtime_name = argv[argv.index("--job-name") + 1]
        self.assertTrue(runtime_name.startswith("job-"))
        self.assertEqual(harbor_run.job_dir, (run_log.root / "harbor-job").resolve())
        self.assertIn(str(runtime_parent / runtime_name / "job.log"), run_log_text)
        self.assertIn("trial.log", run_log_text)

    @patch.object(HarborRunner, "_run_streaming")
    def test_user_job_name_is_kept_when_the_run_log_holds_the_jobs_dir(self, run_mock):
        run_mock.return_value.returncode = 0
        run_mock.return_value.stdout = ""
        run_mock.return_value.stderr = ""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            run_log = HarborRunLog.create("task", "codex", "gpt-5.5", root / "out")
            prepared = self._prepared(root)
            config = HarborEvaluationConfig(harbor_args=("--job-name", "night"))

            harbor_run = HarborRunner().run(prepared, config, run_log=run_log)

        argv = run_mock.call_args.args[0]
        self.assertEqual(argv[argv.index("--jobs-dir") + 1], str((prepared.root / "runtime-jobs").resolve()))
        self.assertNotIn("night", argv)
        self.assertEqual(argv.count("--job-name"), 1)
        self.assertEqual(harbor_run.job_dir, (run_log.root / "night").resolve())

    def test_cli_accepts_several_task_roots_and_forwards_harbor_arguments(self):
        args, harbor_args = build_parser().parse_known_args(
            [
                "harbor-evaluate",
                "task-a",
                "task-b",
                "--evaluation-level",
                "issue",
                "--judge-model",
                "judge-model",
                "--harbor-temp-dir",
                "custom-temp",
                "--huggingface-mirror",
                "https://hf-mirror.com",
                "--models-dir",
                "m",
                "--output-root",
                "custom-out",
                "--agent",
                "codex",
                "--model",
                "gpt-test",
                "--env",
                "daytona",
                "--n-concurrent",
                "8",
            ]
        )

        self.assertEqual(args.task_root, ["task-a", "task-b"])
        self.assertEqual(args.evaluation_level, "issue")
        self.assertEqual(args.judge_model, "judge-model")
        self.assertEqual(args.harbor_temp_dir, Path("custom-temp"))
        self.assertEqual(args.huggingface_mirror, "https://hf-mirror.com")
        self.assertEqual(args.models_dir, "m")
        self.assertEqual(args.output_root, "custom-out")
        self.assertEqual(
            harbor_args,
            [
                "--agent",
                "codex",
                "--model",
                "gpt-test",
                "--env",
                "daytona",
                "--n-concurrent",
                "8",
            ],
        )

    def test_temp_run_directory_uses_configured_parent(self):
        package = self.package
        with tempfile.TemporaryDirectory() as temp_dir:
            parent = Path(temp_dir) / "harbor-tmp"
            unit = make_unit(package, "solution")
            run_dir = HarborEvaluator._make_run_dir(
                [unit],
                parent,
            )
            try:
                self.assertEqual(run_dir.parent, parent.resolve())
                # The run directory is an ancestor of every bind-mount source, and
                # /proc/mounts inside the containers shows the full source path -- so
                # the task id appears only as a digest, never spelled out.
                self.assertTrue(
                    run_dir.name.startswith(f"autorlbench-harbor-{unit.opaque_id}-solution-")
                )
                self.assertNotIn(package.task_id, run_dir.name)
            finally:
                shutil.rmtree(run_dir)

    def test_staging_parent_cannot_expose_catalog_identity(self):
        unit = make_unit(self.package, "issue")
        for component in (self.package.task_id.upper().replace("_", "-"),
                          "b410425e", "TRL-DAPO-ACCUMULATION-NORMALIZATION"):
            with self.subTest(component=component), self.assertRaisesRegex(ValueError, "task identity"):
                HarborEvaluator._make_run_dir([unit], Path(self._fixture.name) / component)

    def test_temp_run_directory_is_named_for_the_batch(self):
        package = self.package
        with tempfile.TemporaryDirectory() as temp_dir:
            parent = Path(temp_dir) / "harbor-tmp"
            run_dir = HarborEvaluator._make_run_dir(
                [make_unit(package, "solution"), make_unit(package, "issue")],
                parent,
            )
            try:
                self.assertTrue(run_dir.name.startswith("autorlbench-harbor-batch-2-"))
            finally:
                shutil.rmtree(run_dir)


class ExpandTaskRootsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _task(self, path: Path) -> Path:
        path.mkdir(parents=True)
        (path / "task.toml").write_text('title = "x"\n', encoding="utf-8")
        return path

    def test_task_directory_is_used_as_is(self):
        task = self._task(self.root / "task-a")

        self.assertEqual(expand_task_roots([str(task)]), [task])

    def test_parent_directory_expands_to_its_tasks(self):
        family = self.root / "family"
        second = self._task(family / "task-b")
        first = self._task(family / "task-a")
        (family / "not-a-task").mkdir()

        self.assertEqual(expand_task_roots([str(family)]), [first, second])

    def test_repeated_paths_are_submitted_once(self):
        family = self.root / "family"
        task = self._task(family / "task-a")

        roots = expand_task_roots([str(family), str(task)])

        self.assertEqual(roots, [task])

    def test_directory_without_tasks_is_rejected(self):
        empty = self.root / "empty"
        empty.mkdir()

        with self.assertRaises(SystemExit):
            expand_task_roots([str(empty)])

    def test_missing_path_is_rejected(self):
        with self.assertRaises(SystemExit):
            expand_task_roots([str(self.root / "absent")])


class HarborResultMapperTests(FixtureTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.unit = make_unit(self.package, "solution")
        self.prepared = PreparedHarborTask(
            root=self.root / "prepared",
            tasks_dir=self.root / "prepared" / "tasks",
            units=[self.unit],
        )
        self.job_dir = self.root / "job"
        self.trial_dir = self.job_dir / "trial-1"
        (self.trial_dir / "artifacts").mkdir(parents=True)
        (self.trial_dir / "verifier").mkdir()
        shutil.copytree(
            self.package.paths.workspace,
            self.trial_dir / "artifacts" / "workspace",
        )
        self._write_manifest("ok")
        (self.trial_dir / "verifier" / "autorlbench-result.json").write_text(
            json.dumps(
                {
                    "passed": True,
                    "score": 0.75,
                    "metrics": {"tests_run": 4},
                }
            ),
            encoding="utf-8",
        )
        (self.trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "trial_name": "trial-1",
                    "task_name": self.unit.harbor_task_name,
                    "verifier_environment_mode": "separate",
                    "verifier_result": {"rewards": {"reward": 0.75}},
                    "exception_info": None,
                }
            ),
            encoding="utf-8",
        )
        (self.job_dir / "result.json").write_text(
            json.dumps({"n_total_trials": 1, "stats": {"n_completed_trials": 1}}),
            encoding="utf-8",
        )

    def _write_manifest(self, status: str) -> None:
        (self.trial_dir / "artifacts" / "manifest.json").write_text(
            json.dumps(
                [
                    {
                        "source": "/workspace",
                        "destination": "artifacts/workspace",
                        "type": "directory",
                        "status": status,
                    }
                ]
            ),
            encoding="utf-8",
        )

    def _command(self, returncode: int = 0, stderr: str = "") -> CommandResult:
        return CommandResult(
            argv=["harbor", "run"],
            returncode=returncode,
            stdout="",
            stderr=stderr,
            timed_out=False,
            duration_s=1.0,
            cwd=str(self.root),
        )

    def _report(self, prepared: PreparedHarborTask | None = None):
        return HarborResultMapper().map(
            prepared or self.prepared,
            HarborRun(command=self._command(), job_dir=self.job_dir),
            HarborEvaluationConfig(),
        )

    def _map(self):
        return self._report().trials[0]

    def test_maps_harbor_trial_and_autorlbench_metrics(self):
        result = self._map()

        self.assertTrue(result.passed)
        self.assertEqual(result.score, 0.75)
        self.assertEqual(result.task_id, self.package.task_id)
        self.assertEqual(result.workspace_before_hash, "before")
        self.assertEqual(result.metrics["tests_run"], 4)
        self.assertEqual(result.metrics["harbor_rewards"], {"reward": 0.75})
        self.assertTrue((self.trial_dir / "report.json").is_file())
        self.assertTrue(
            (self.trial_dir / "autorlbench-harbor-command.json").is_file()
        )

    def test_workspace_artifact_failure_fails_closed(self):
        self._write_manifest("failed")

        result = self._map()

        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0.0)
        self.assertIn("/workspace", result.metrics["infrastructure_errors"][0])

    def test_special_workspace_artifact_fails_closed_without_hashing_it(self):
        import os
        os.mkfifo(self.trial_dir / "artifacts/workspace/pipe")
        result = self._map()
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0.0)
        self.assertEqual(result.workspace_after_hash, "")
        self.assertTrue(any("special file" in error for error in result.metrics["infrastructure_errors"]))

    def test_symlink_workspace_root_fails_closed(self):
        workspace = self.trial_dir / "artifacts/workspace"
        shutil.rmtree(workspace)
        workspace.symlink_to(self.package.paths.workspace, target_is_directory=True)
        result = self._map()
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0.0)
        self.assertEqual(result.workspace_after_hash, "")

    def test_missing_verifier_result_cannot_use_agent_artifact_or_harbor_reward(self):
        (self.trial_dir / "verifier/autorlbench-result.json").unlink()
        fallback = self.trial_dir / "artifacts/logs/artifacts/result.json"
        fallback.parent.mkdir(parents=True)
        fallback.write_text('{"passed": true, "score": 1}')
        trial_path = self.trial_dir / "result.json"
        trial = json.loads(trial_path.read_text())
        trial["verifier_result"]["rewards"]["reward"] = 1
        trial_path.write_text(json.dumps(trial))
        result = self._map()
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0)
        self.assertIn("verifier result is missing", result.metrics["infrastructure_errors"][0])

    def test_unsafe_verifier_result_fails_closed(self):
        target = self.trial_dir / "verifier/autorlbench-result.json"
        secret = self.root / "secret.json"
        secret.write_text('{"passed": true, "score": 1, "private": "oracle"}')
        for kind in ("symlink", "hardlink", "fifo", "invalid"):
            with self.subTest(kind=kind):
                target.unlink()
                if kind == "symlink":
                    target.symlink_to(secret)
                elif kind == "hardlink":
                    os.link(secret, target)
                elif kind == "fifo":
                    os.mkfifo(target)
                else:
                    target.write_text("not json")
                result = self._map()
                self.assertFalse(result.passed)
                self.assertEqual(result.score, 0)
                self.assertNotIn("private", result.metrics)
                self.assertTrue(result.metrics["infrastructure_errors"])

    def test_symlink_verifier_directory_fails_closed(self):
        outside = self.root / "outside-verifier"
        (self.trial_dir / "verifier").rename(outside)
        (self.trial_dir / "verifier").symlink_to(outside, target_is_directory=True)
        result = self._map()
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0)

    def test_symlink_artifact_manifest_fails_closed(self):
        target = self.trial_dir / "artifacts/manifest.json"
        outside = self.root / "manifest.json"
        target.rename(outside)
        target.symlink_to(outside)
        result = self._map()
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0)
        self.assertIn("artifact manifest is invalid", result.metrics["infrastructure_errors"][0])

    def test_only_valid_top_level_scores_are_authoritative(self):
        target = self.trial_dir / "verifier/autorlbench-result.json"
        for payload in ({"metrics": {"score": 1}}, {"score": True}, {"score": float("nan")},
                        {"score": 2}, {"score": 1, "passed": "true"}):
            with self.subTest(payload=payload):
                target.write_text(json.dumps(payload))
                result = self._map()
                self.assertFalse(result.passed)
                self.assertEqual(result.score, 0)
                self.assertTrue(result.metrics["infrastructure_errors"])
        target.write_text(json.dumps({"score": 0.5, "metrics": {"passed": True, "score": 1}}))
        result = self._map()
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0.5)
        target.write_text(json.dumps({"score": 1, "passed": True, "pass": False}))
        result = self._map()
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0)

    def test_report_writes_never_follow_existing_links(self):
        secret = self.root / "secret.txt"
        secret.write_text("private")
        outputs = [self.trial_dir / "report.json", self.trial_dir / "autorlbench-harbor-command.json",
                   self.job_dir / "autorlbench-report.json"]
        for output in outputs:
            output.symlink_to(secret)
        result = self._map()
        self.assertTrue(result.passed)
        self.assertEqual(secret.read_text(), "private")
        for output in outputs:
            self.assertFalse(output.is_symlink())
            self.assertIsInstance(json.loads(output.read_text()), dict)

    def test_shared_verifier_results_cannot_receive_credit(self):
        result_path = self.trial_dir / "result.json"
        trial = json.loads(result_path.read_text())
        trial["verifier_environment_mode"] = "shared"
        result_path.write_text(json.dumps(trial))
        result = self._map()
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0.0)
        self.assertIn("isolated verifier", result.metrics["infrastructure_errors"][0])

    def test_missing_prepared_artifact_fails_closed(self):
        from dataclasses import replace
        unit = replace(self.unit, prepared=self.root / "prepared")
        prepared = replace(self.prepared, units=[unit])
        result = self._report(prepared).trials[0]
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0.0)
        self.assertIn("prepared inputs", result.metrics["infrastructure_errors"][0])

    def test_maps_all_trials_into_a_job_report(self):
        second_trial = self.job_dir / "trial-2"
        shutil.copytree(self.trial_dir, second_trial)
        second_result = json.loads(
            (second_trial / "result.json").read_text(encoding="utf-8")
        )
        second_result["trial_name"] = "trial-2"
        (second_trial / "result.json").write_text(
            json.dumps(second_result), encoding="utf-8"
        )

        report = self._report()

        self.assertEqual(len(report.trials), 2)
        self.assertTrue(report.passed)
        self.assertEqual(report.score, 0.75)
        self.assertEqual(report.to_dict()["task_ids"], [self.package.task_id])
        self.assertTrue((self.job_dir / "autorlbench-report.json").is_file())

    def test_each_trial_is_mapped_back_to_its_own_task(self):
        other_unit = make_unit(self.other_package(), "solution", "other-before")
        second_trial = self.job_dir / "trial-2"
        shutil.copytree(self.trial_dir, second_trial)
        (second_trial / "result.json").write_text(
            json.dumps(
                {
                    "trial_name": "trial-2",
                    "task_name": other_unit.harbor_task_name,
                    "verifier_environment_mode": "separate",
                    "verifier_result": {"rewards": {"reward": 0.75}},
                    "exception_info": None,
                }
            ),
            encoding="utf-8",
        )
        prepared = PreparedHarborTask(
            root=self.prepared.root,
            tasks_dir=self.prepared.tasks_dir,
            units=[self.unit, other_unit],
        )

        report = self._report(prepared)

        by_task = {trial.task_id: trial for trial in report.trials}
        self.assertEqual(
            set(by_task),
            {self.package.task_id, other_unit.package.task_id},
        )
        self.assertEqual(by_task[self.package.task_id].workspace_before_hash, "before")
        self.assertEqual(
            by_task[other_unit.package.task_id].workspace_before_hash,
            "other-before",
        )
        self.assertEqual(
            report.to_dict()["task_ids"],
            [self.package.task_id, other_unit.package.task_id],
        )
        self.assertEqual(report.to_dict()["n_completed_tasks"], 2)
        self.assertEqual(report.to_dict()["missing_task_ids"], [])

    def test_report_fails_when_a_materialized_task_has_no_trial(self):
        other_unit = make_unit(self.other_package(), "solution")
        prepared = PreparedHarborTask(
            root=self.prepared.root,
            tasks_dir=self.prepared.tasks_dir,
            units=[self.unit, other_unit],
        )

        report = self._report(prepared)

        self.assertFalse(report.passed)
        self.assertEqual(report.completed_task_ids, (self.package.task_id,))
        self.assertEqual(report.missing_task_ids, (other_unit.package.task_id,))
        self.assertEqual(report.to_dict()["n_completed_tasks"], 1)
        self.assertEqual(
            report.to_dict()["missing_task_ids"],
            [other_unit.package.task_id],
        )

    @patch("autorlbench.cli.HarborEvaluator.evaluate")
    def test_cli_keeps_batch_report_when_only_one_task_has_a_trial(self, evaluate):
        other_unit = make_unit(self.other_package(), "solution")
        prepared = PreparedHarborTask(
            root=self.prepared.root,
            tasks_dir=self.prepared.tasks_dir,
            units=[self.unit, other_unit],
        )
        evaluate.return_value = self._report(prepared)
        stdout = io.StringIO()

        with redirect_stdout(stdout):
            returncode = cli_main(
                [
                    "harbor-evaluate",
                    str(self.task_root),
                    str(other_unit.package.paths.root),
                ]
            )

        payload = json.loads(stdout.getvalue())
        self.assertEqual(returncode, 1)
        self.assertEqual(
            payload["task_ids"],
            [self.package.task_id, other_unit.package.task_id],
        )
        self.assertEqual(payload["missing_task_ids"], [other_unit.package.task_id])

    def test_unknown_task_name_in_a_batch_is_an_error(self):
        prepared = PreparedHarborTask(
            root=self.prepared.root,
            tasks_dir=self.prepared.tasks_dir,
            units=[self.unit, make_unit(self.other_package(), "solution")],
        )
        trial = json.loads((self.trial_dir / "result.json").read_text(encoding="utf-8"))
        trial["task_name"] = "autorlbench/unrelated-solution"
        (self.trial_dir / "result.json").write_text(
            json.dumps(trial), encoding="utf-8"
        )

        with self.assertRaisesRegex(HarborAdapterError, "does not match any"):
            self._report(prepared)

    def test_reads_legacy_embedded_trial_results(self):
        (self.trial_dir / "result.json").unlink()
        (self.job_dir / "result.json").write_text(
            json.dumps(
                {
                    "trial_results": [
                        {
                            "trial_name": "trial-1",
                            "task_name": self.unit.harbor_task_name,
                            "verifier_environment_mode": "separate",
                            "verifier_result": {"rewards": {"reward": 0.75}},
                            "exception_info": None,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

        result = self._map()

        self.assertTrue(result.passed)
        self.assertEqual(result.score, 0.75)

    def test_single_task_trial_without_task_name_still_maps(self):
        trial = json.loads((self.trial_dir / "result.json").read_text(encoding="utf-8"))
        del trial["task_name"]
        (self.trial_dir / "result.json").write_text(
            json.dumps(trial), encoding="utf-8"
        )

        result = self._map()

        self.assertEqual(result.task_id, self.package.task_id)

    def test_unknown_task_name_in_a_single_task_job_is_an_error(self):
        trial = json.loads((self.trial_dir / "result.json").read_text(encoding="utf-8"))
        trial["task_name"] = "autorlbench/unrelated-solution"
        (self.trial_dir / "result.json").write_text(
            json.dumps(trial), encoding="utf-8"
        )

        with self.assertRaisesRegex(HarborAdapterError, "does not match any"):
            self._report()

    def test_failed_harbor_command_without_result_has_a_clear_error(self):
        (self.job_dir / "result.json").unlink()

        with self.assertRaisesRegex(HarborAdapterError, "exit code 2"):
            HarborResultMapper().map(
                self.prepared,
                HarborRun(
                    command=self._command(returncode=2, stderr="invalid option"),
                    job_dir=self.job_dir,
                ),
                HarborEvaluationConfig(),
            )


class HarborPreparerTests(FixtureTestCase):
    def _preparer(self, prepare_result):
        evaluator = MagicMock()
        staged = MagicMock(
            workspace=self.root / "ws",
            prepared=self.root / "prep",
            environment=self.root / "env",
        )
        evaluator._prepare_run.return_value = staged
        evaluator.runtime.ensure_environment.return_value = MagicMock(reference="img:tag")
        evaluator._run_prepare.return_value = prepare_result
        return HarborPreparer(evaluator), evaluator

    def _result(self, returncode: int) -> CommandResult:
        return CommandResult(
            argv=["prepare"], returncode=returncode, stdout="", stderr="boom\n",
            timed_out=False, duration_s=0.1, cwd="/",
        )

    def test_prepare_runs_in_the_task_image_and_stages_the_unit(self):
        preparer, evaluator = self._preparer(self._result(0))
        config = HarborEvaluationConfig(
            huggingface_mirror="https://hf-mirror.com/",
            models_dir=self.root / "models",
            datasets_dir=self.root / "datasets",
        )

        unit = preparer.prepare(make_unit(self.package, "solution"), self.root / "w", config)

        self.assertEqual(unit.workspace, self.root / "ws")
        self.assertEqual(unit.prepared, self.root / "prep")
        self.assertEqual(unit.environment, self.root / "env")
        self.assertEqual(
            evaluator.runtime.ensure_environment.call_args.args[0],
            EnvironmentImage(FIXTURE_REF),
        )
        eval_config = evaluator._prepare_run.call_args.args[2]
        self.assertEqual(eval_config.huggingface_mirror, "https://hf-mirror.com")
        self.assertEqual(eval_config.models_dir, (self.root / "models").resolve())
        self.assertEqual(eval_config.work_dir, self.root / "w")
        # Without a run log the stage keeps its default live-log behavior.
        self.assertIsNone(evaluator._run_prepare.call_args.kwargs.get("live_log_path"))

    def test_prepare_streams_into_the_run_log(self):
        preparer, evaluator = self._preparer(self._result(0))
        run_log = HarborRunLog.create(
            self.package.task_id, "codex", "gpt-5.5", self.root / "out"
        )

        preparer.prepare(
            make_unit(self.package, "solution"),
            self.root / "w",
            HarborEvaluationConfig(),
            run_log=run_log,
        )

        self.assertEqual(
            evaluator._run_prepare.call_args.kwargs.get("live_log_path"),
            run_log.prepare_log_path,
        )

    def test_prepare_failure_stops_the_task(self):
        preparer, _ = self._preparer(self._result(3))

        with self.assertRaisesRegex(HarborAdapterError, "prepare failed with exit 3"):
            preparer.prepare(
                make_unit(self.package, "solution"), self.root / "w", HarborEvaluationConfig()
            )

    def test_task_without_prepare_still_stages(self):
        preparer, _ = self._preparer(None)

        unit = preparer.prepare(
            make_unit(self.package, "solution"), self.root / "w", HarborEvaluationConfig()
        )

        self.assertEqual(unit.prepared, self.root / "prep")


class HarborEvaluatorFlowTests(FixtureTestCase):
    """prepare, materialize, one Harbor job per task, merge reports."""

    def _config(self, **overrides):
        # output_root must stay inside the test's temporary directory; the default is the
        # repository's outputs/, and a test writing there would litter the checkout.
        overrides.setdefault("output_root", self.root / "out")
        # A command line to record, as the CLI would pass sys.argv.
        overrides.setdefault(
            "invocation_argv", ("python3", "-m", "autorlbench", "harbor-evaluate")
        )
        return HarborEvaluationConfig(temp_dir=self.root / "tmp", **overrides)

    def _evaluator(self, fail_prepare_for=(), job_dir_outside_run_log=False):
        preparer = MagicMock()

        def prepare(unit, work_dir, config, run_log=None):
            if unit.package.task_id in fail_prepare_for:
                raise HarborAdapterError("prepare failed with exit 1")
            workspace = work_dir / "workspace"
            shutil.copytree(unit.package.paths.workspace, workspace)
            return HarborTaskUnit(
                package=unit.package,
                evaluation=unit.evaluation,
                workspace_before_hash=unit.workspace_before_hash,
                workspace=workspace,
                prepared=work_dir,
            )

        preparer.prepare.side_effect = prepare
        runner = MagicMock()
        seen = []

        def run(prepared, config, job_name_suffix=None, run_log=None):
            task_dir = prepared.task_dir(prepared.units[0])
            seen.append(
                (
                    [unit.package.task_id for unit in prepared.units],
                    job_name_suffix,
                    (task_dir / "task.toml").read_text(encoding="utf-8"),
                    sorted(p.name for p in (task_dir / "environment").iterdir()),
                )
            )
            # Mirror HarborRunner: the job directory sits inside the run log directory,
            # except when something else (a user -c config) placed it elsewhere.
            if run_log is not None and not job_dir_outside_run_log:
                job_dir = run_log.root / "harbor-job"
                job_dir.mkdir(parents=True, exist_ok=True)
            else:
                job_dir = self.root / f"job{len(seen)}"
            return HarborRun(command=_command(), job_dir=job_dir)

        runner.run.side_effect = run
        mapper = MagicMock()

        def map_(prepared, harbor_run, config):
            unit = prepared.units[0]
            return HarborEvaluationReport(
                task_ids=[unit.package.task_id],
                evaluation_level=config.evaluation_level,
                trials=[_trial(unit.package.task_id, harbor_run.job_dir)],
                report_dir=harbor_run.job_dir,
                command=harbor_run.command,
            )

        mapper.map.side_effect = map_
        evaluator = HarborEvaluator(
            runner=runner, result_mapper=mapper, preparer=preparer
        )
        return evaluator, seen

    def test_single_task_is_prepared_then_run_on_its_prebuilt_image(self):
        evaluator, seen = self._evaluator()

        report = evaluator.evaluate(self.task_root, self._config())

        self.assertEqual(report.task_ids, (self.package.task_id,))
        (task_ids, suffix, task_toml, uploaded), = seen
        self.assertIsNone(suffix)
        self.assertIn("docker_image", task_toml)
        self.assertIn("pkg", uploaded)
        # Temporary directories (prepare staging + materialized tasks) are deleted after the run.
        self.assertEqual(list((self.root / "tmp").iterdir()), [])
        # The persistent run log outlives that cleanup, with the stage logs and command record.
        (run_dir,) = (self.root / "out" / self.package.task_id / "default-default").iterdir()
        self.assertEqual(
            sorted(path.name for path in run_dir.iterdir()),
            ["command.sh", "harbor-command.sh", "harbor-job", "report.json", "run.log"],
        )
        self.assertIn("[RESULT]", (run_dir / "run.log").read_text(encoding="utf-8"))
        # The Harbor job directory lives next to the stage logs, not behind a symlink.
        self.assertTrue((run_dir / "harbor-job").is_dir())
        self.assertFalse((run_dir / "harbor-job").is_symlink())
        self.assertTrue((run_dir / "command.sh").stat().st_mode & stat.S_IXUSR)

    def test_a_job_dir_outside_the_run_log_gets_the_fallback_symlink(self):
        # A user -c harbor config can place the job directory anywhere; the run log then
        # keeps only a pointer to it instead of holding it.
        evaluator, _ = self._evaluator(job_dir_outside_run_log=True)

        evaluator.evaluate(self.task_root, self._config())

        (run_dir,) = (self.root / "out" / self.package.task_id / "default-default").iterdir()
        self.assertEqual((run_dir / "harbor-job").resolve(), (self.root / "job1").resolve())
        self.assertTrue((run_dir / "harbor-job").is_symlink())

    def test_batch_runs_one_job_per_task_and_merges_reports(self):
        other = self.other_package()
        evaluator, seen = self._evaluator()

        report = evaluator.evaluate([self.task_root, other.paths.root], self._config())

        self.assertEqual([entry[0] for entry in seen], [[self.package.task_id], [other.task_id]])
        self.assertTrue(all(entry[1] for entry in seen))
        self.assertEqual(report.task_ids, (self.package.task_id, other.task_id))
        self.assertEqual(len(report.trials), 2)
        # One run log directory per task, each holding its own harbor-job directory.
        # config.output_root is resolved, so the iterdir path needs the same treatment.
        (other_run_dir,) = (self.root / "out" / other.task_id / "default-default").iterdir()
        self.assertEqual(report.report_dir, (other_run_dir / "harbor-job").resolve())
        self.assertTrue(report.passed)

    def test_prepare_failure_in_a_batch_leaves_the_task_missing(self):
        other = self.other_package()
        evaluator, seen = self._evaluator(fail_prepare_for={other.task_id})

        report = evaluator.evaluate([self.task_root, other.paths.root], self._config())

        self.assertEqual(len(seen), 1)
        self.assertEqual(report.missing_task_ids, (other.task_id,))
        self.assertFalse(report.passed)

    def test_prepare_failure_of_a_single_task_propagates(self):
        evaluator, _ = self._evaluator(fail_prepare_for={self.package.task_id})

        with self.assertRaisesRegex(HarborAdapterError, "prepare failed"):
            evaluator.evaluate(self.task_root, self._config())
        # The failure is recorded in the run log that outlives the deleted staging.
        (run_dir,) = (self.root / "out" / self.package.task_id / "default-default").iterdir()
        run_log = (run_dir / "run.log").read_text(encoding="utf-8")
        self.assertIn("prepare running", run_log)
        self.assertIn("ERROR", run_log)

    def test_invocation_argv_lands_in_command_sh(self):
        evaluator, _ = self._evaluator()

        evaluator.evaluate(
            self.task_root,
            self._config(
                invocation_argv=(
                    "python3", "-m", "autorlbench", "harbor-evaluate", str(self.task_root),
                    "--agent", "codex", "--model", "gpt-5.5",
                ),
                harbor_args=("--agent", "codex", "--model", "gpt-5.5"),
            ),
        )

        (run_dir,) = (self.root / "out" / self.package.task_id / "codex-gpt-5.5").iterdir()
        script = (run_dir / "command.sh").read_text(encoding="utf-8")
        self.assertIn(
            f"python3 -m autorlbench harbor-evaluate {self.task_root} "
            "--agent codex --model gpt-5.5",
            script,
        )
        self.assertIn(f"# run from {Path.cwd().resolve()}", script)


def _command() -> CommandResult:
    return CommandResult(
        argv=["harbor", "run"], returncode=0, stdout="", stderr="",
        timed_out=False, duration_s=1.0, cwd="/",
    )


class HarborRunLabelTests(unittest.TestCase):
    def test_agent_and_model_are_parsed_from_forwarded_args(self):
        self.assertEqual(
            harbor_run_label(("--agent", "codex", "--model", "gpt-5.5")),
            ("codex", "gpt-5.5"),
        )

    def test_equals_form_and_short_flags_are_parsed(self):
        self.assertEqual(
            harbor_run_label(("--agent=claude code", "-m", "sonnet 5")),
            ("claude-code", "sonnet-5"),
        )

    def test_missing_values_fall_back_to_default(self):
        self.assertEqual(harbor_run_label(()), ("default", "default"))
        self.assertEqual(harbor_run_label(("-a", "codex",)), ("codex", "default"))


class HarborRunLogTests(unittest.TestCase):
    def test_directory_is_laid_out_task_agent_model_timestamp(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_log = HarborRunLog.create(
                "verl/grpo: advantage", "codex", "gpt-5.5", Path(temp_dir)
            )
            label_dir = Path(temp_dir) / "verl-grpo-advantage" / "codex-gpt-5.5"
            (run_dir,) = label_dir.iterdir()
            self.assertEqual(run_log.root, run_dir)
            self.assertRegex(run_dir.name, r"^\d{8}-\d{6}$")

    def test_command_script_records_the_command_verbatim(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_log = HarborRunLog.create("task", "codex", "m", Path(temp_dir))
            run_log.write_command(
                ("python3", "-m", "autorlbench", "harbor-evaluate", "tasks/x", "--agent", "codex"),
                cwd=Path("/repo"),
            )
            script = (run_log.root / "command.sh").read_text(encoding="utf-8")
            self.assertIn(
                "python3 -m autorlbench harbor-evaluate tasks/x --agent codex\n", script
            )
            self.assertIn("# run from /repo", script)
            self.assertTrue((run_log.root / "command.sh").stat().st_mode & stat.S_IXUSR)

    def test_harbor_command_script_carries_the_ephemeral_path_note(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_log = HarborRunLog.create("task", "codex", "m", Path(temp_dir))
            run_log.write_harbor_command(("harbor", "run", "--path", "/tmp/t"), cwd=Path("/repo"))
            script = (run_log.root / "harbor-command.sh").read_text(encoding="utf-8")
            self.assertIn("harbor run --path /tmp/t\n", script)
            self.assertIn("deletes after the run", script)

    def test_log_finish_and_link(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_log = HarborRunLog.create("task", "codex", "m", Path(temp_dir))
            run_log.log("stage one")
            run_log.finish(passed=True, score=1.0, n_trials=2)
            contents = (run_log.root / "run.log").read_text(encoding="utf-8")
            self.assertIn("stage one", contents)
            self.assertIn("[RESULT] passed=true score=1.0 trials=2", contents)
            job_dir = Path(temp_dir) / "job"
            job_dir.mkdir()
            run_log.link_job_dir(job_dir)
            self.assertEqual((run_log.root / "harbor-job").resolve(), job_dir.resolve())


class HarborRunnerLogPathTests(unittest.TestCase):
    def test_run_streaming_writes_both_streams_to_the_log_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "harbor.log"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                completed = HarborRunner._run_streaming(
                    ["sh", "-c", "echo out-line; echo error-line >&2"],
                    Path.cwd(),
                    log_path=log_path,
                )
            self.assertEqual(completed.returncode, 0)
            combined = log_path.read_text(encoding="utf-8")
            self.assertIn("out-line\n", combined)
            self.assertIn("error-line\n", combined)
            # stdout and stderr stay separately captured for the report.
            self.assertEqual(completed.stdout, "out-line\n")
            self.assertIn("error-line\n", completed.stderr)


def _trial(task_id: str, report_dir: Path):
    from autorlbench.core.types import EvaluationResult

    return EvaluationResult(
        task_id=task_id, evaluation_level="solution", passed=True, score=1.0,
        metrics={}, report_dir=report_dir, workspace_before_hash="b",
        workspace_after_hash="a", metadata={},
    )


if __name__ == "__main__":
    unittest.main()

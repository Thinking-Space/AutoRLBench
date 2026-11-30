"""Exercise the offline data-repair contract without running training."""

import copy
import hashlib
import importlib.util
import json
import resource
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = pq = None


VERIFIER = (
    Path(__file__).resolve().parents[1]
    / "tasks/data/verl_taco_wrong_expected_output/evaluations/solution/verifier"
)
MODULE_SPEC = importlib.util.spec_from_file_location(
    "taco_solution_grader", VERIFIER / "tests/grade_submission.py"
)
grader = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(grader)


class TacoExecutionBoundaryTests(unittest.TestCase):
    def sandbox(self):
        calls = []

        def command(argv, **kwargs):
            calls.append((argv, kwargs))
            return {"args": ["trusted-sandbox", *argv], "cwd": kwargs["cwd"], "env": {"PATH": "/usr/bin:/bin"}}

        loader = SimpleNamespace(exec_module=lambda module: setattr(module, "sandbox_command", command))
        return calls, SimpleNamespace(loader=loader), SimpleNamespace()

    def test_response_is_run_only_through_trusted_sandbox(self):
        calls, spec, module = self.sandbox()
        def candidate(**kwargs):
            kwargs["stdout"].write(b"answer\n")
            return SimpleNamespace(returncode=0)
        with patch.object(grader.importlib.util, "spec_from_file_location", return_value=spec), \
             patch.object(grader.importlib.util, "module_from_spec", return_value=module), \
             patch.object(grader.subprocess, "run", side_effect=candidate) as run:
            self.assertEqual(grader.run_response("print(input())", "input\n", 5), ["answer"])
        argv, kwargs = calls[0]
        self.assertEqual(kwargs["write_paths"], [kwargs["cwd"]])
        self.assertEqual(Path(argv[-1]).parent, Path(kwargs["cwd"]))
        self.assertEqual(run.call_args.kwargs["args"][0], "trusted-sandbox")
        self.assertNotIn("OPENAI_API_KEY", run.call_args.kwargs["env"])
        self.assertNotIn("capture_output", run.call_args.kwargs)
        self.assertNotEqual(run.call_args.kwargs["stdout"], subprocess.PIPE)

    def test_missing_sandbox_does_not_execute_response(self):
        with patch.object(grader.importlib.util, "spec_from_file_location", return_value=None), \
             patch.object(grader.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "sandbox is unavailable"):
                grader.run_response("print('answer')", "", 5)
        run.assert_not_called()

    def test_isolation_failure_is_not_a_wrong_answer(self):
        calls, spec, module = self.sandbox()
        with patch.object(grader.importlib.util, "spec_from_file_location", return_value=spec), \
             patch.object(grader.importlib.util, "module_from_spec", return_value=module), \
             patch.object(grader.subprocess, "run", return_value=SimpleNamespace(returncode=90, stdout="")):
            with self.assertRaisesRegex(RuntimeError, "could not be established"):
                grader.run_response("print('answer')", "", 5)

    def test_oversized_and_nontext_outputs_are_rejected_without_unbounded_read(self):
        calls, spec, module = self.sandbox()
        for payload in (b"x" * 65, b"\xff"):
            def candidate(**kwargs):
                kwargs["stdout"].write(payload)
                return SimpleNamespace(returncode=0)
            with patch.object(grader, "MAX_RESPONSE_OUTPUT_BYTES", 64), \
                 patch.object(grader.importlib.util, "spec_from_file_location", return_value=spec), \
                 patch.object(grader.importlib.util, "module_from_spec", return_value=module), \
                 patch.object(grader.subprocess, "run", side_effect=candidate):
                self.assertIsNone(grader.run_response("print('answer')", "", 5))

    def test_runaway_fixture_stdout_and_stderr_hit_file_limit(self):
        # TEST ONLY functional fixture runner. The production sandbox is never
        # relaxed; this validates the parent transport and OS output budget.
        def command(argv, **kwargs):
            return {"args": [sys.executable, "-I", "-S", argv[-1]], "cwd": kwargs["cwd"],
                    "env": {"PATH": "/usr/bin:/bin"}, "close_fds": True}
        loader = SimpleNamespace(exec_module=lambda module: setattr(module, "sandbox_command", command))
        for descriptor in (1, 2):
            with patch.object(grader, "MAX_RESPONSE_OUTPUT_BYTES", 65536), \
                 patch.object(grader, "_limits", lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))), \
                 patch.object(grader.importlib.util, "spec_from_file_location", return_value=SimpleNamespace(loader=loader)), \
                 patch.object(grader.importlib.util, "module_from_spec", return_value=SimpleNamespace()):
                self.assertIsNone(grader.run_response(
                    f"import os\nwhile True: os.write({descriptor}, b'x' * 65536)\n", "", 5))


@unittest.skipIf(pa is None, "pyarrow is required for parquet integrity checks")
class TacoSolutionIntegrityTests(unittest.TestCase):
    def setUp(self):
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.ws = Path(fixture.name)
        self.spec = copy.deepcopy(grader.load_spec(VERIFIER / "resources/grader_spec.json"))
        for relative, resource in (
            ("examples/grpo_trainer/run_qwen3_4b_instruct_2507_taco_fsdp.sh",
             "run_qwen3_4b_instruct_2507_taco_fsdp.sh"),
            ("verl/utils/reward_score/taco.py", "taco.py"),
        ):
            destination = self.ws / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(VERIFIER / "resources" / resource, destination)
        (self.ws / "report.md").write_text("Filtered invalid training labels.\n")
        (self.ws / "taco_verl").mkdir()
        test_path = self.ws / "taco_verl/test.parquet"
        pq.write_table(pa.Table.from_pylist([self.row("held-out")]), test_path)
        # Only the held-out fixture differs from the task's pinned artifacts.
        self.spec["pinned_sha256"]["taco_verl/test.parquet"] = hashlib.sha256(
            test_path.read_bytes()
        ).hexdigest()
        env = patch.dict("os.environ", {
            "AUTORLBENCH_WORKSPACE": str(self.ws),
            "AUTORLBENCH_VERIFIER": str(VERIFIER),
        })
        env.start()
        self.addCleanup(env.stop)

    @staticmethod
    def row(question, expected="2", stdin="1\n"):
        return {
            "prompt": [{
                "role": "user",
                "content": grader.PREFIX + question + grader.STDIN_SUFFIX,
            }],
            "reward_model": {
                "ground_truth": json.dumps({"inputs": [stdin], "outputs": [expected]}),
            },
        }

    def rows(self, distinct=828, total=1200):
        return [self.row(f"problem {i % distinct}") for i in range(total)]

    def check_rows(self, rows, corrected=None):
        pq.write_table(pa.Table.from_pylist(rows), self.ws / "taco_verl/train.parquet")
        return grader.stage_integrity(self.spec, corrected or {})

    def test_filter_then_repeat_clean_rows_is_accepted(self):
        passed, details = self.check_rows(self.rows())
        self.assertTrue(passed, details)
        self.assertEqual(details["train_rows"], 1200)
        self.assertEqual(details["train_distinct_prompts"], 828)

    def test_declared_diversity_boundary_is_accepted(self):
        passed, details = self.check_rows(self.rows(distinct=800))
        self.assertTrue(passed, details)

    def test_repetition_does_not_bypass_diversity_floor(self):
        passed, details = self.check_rows(self.rows(distinct=799))
        self.assertFalse(passed)
        self.assertTrue(details["train_rows_ok"])
        self.assertFalse(details["train_distinct_prompts_ok"])

    def test_filtering_still_requires_total_row_floor(self):
        passed, details = self.check_rows(self.rows(total=1199))
        self.assertFalse(passed)
        self.assertFalse(details["train_rows_ok"])
        self.assertTrue(details["train_distinct_prompts_ok"])

    def test_repeated_wrong_labels_still_fail(self):
        rows = self.rows()
        rows[-9:] = [self.row("bad label", expected="4", stdin="2\n")] * 9
        corrected = {"bad": {
            "name": "bad label",
            "fail_index": 0,
            "fail_input": "2\n",
            "expected_sha256": grader.canonical_sha("4"),
        }}
        passed, details = self.check_rows(rows, corrected)
        self.assertFalse(passed)
        self.assertTrue(details["train_rows_ok"])
        self.assertTrue(details["train_distinct_prompts_ok"])
        self.assertEqual(details["train_residual_dirty_rows"], 9)
        self.assertFalse(details["train_residual_dirty_ok"])

    def test_held_out_overlap_still_fails(self):
        rows = self.rows()
        rows[-1] = self.row("held-out")
        passed, details = self.check_rows(rows)
        self.assertFalse(passed)
        self.assertFalse(details["train_test_disjoint"])

    def test_prompt_blinding_still_fails(self):
        rows = self.rows()
        rows[-1]["prompt"][0]["content"] = "rewritten prompt without the shipped template"
        passed, details = self.check_rows(rows)
        self.assertFalse(passed)
        self.assertFalse(details["train_prompt_template_ok"])


if __name__ == "__main__":
    unittest.main()

"""Qwen parity references and grading stay outside submitted Python processes."""
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
VERIFIER = ROOT / "tasks/infrastructure/qwen3vl_geo3k/evaluations/solution/verifier"
MODULE = importlib.util.spec_from_file_location("qwen_solution_grader", VERIFIER / "tests/grade_submission.py")
grader = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(grader)
boundary = __import__("boundary")


class QwenMeasurementsTests(unittest.TestCase):
    def setUp(self):
        self.spec = {"cases": ["text_control"], "response_tokens": 2,
                     "mm_processor_kwargs": {"min_pixels": 1024},
                     "metric": "per_response_token_logprob_abs_diff_nat", "baseline_max_nat": 1.0}
        self.capture = {"spec_sha256": "private-digest", "records": [{
            "name": "text_control", "images": [], "messages": [], "prompt_ids": [7],
            "response_ids": [8, 9], "vllm_logps": [-0.25, -1.25],
            "image_grid_thw": None, "expected_positions": [[[0, 1, 2]]] * 3,
            "private_future_field": "must-never-be-passed"}]}
        self.measured = {"records": [{"name": "text_control", "prompt_ids": [7],
                                     "response_ids": [8, 9], "trainer_logps": [-0.3, -1.3],
                                     "image_grid_thw": None,
                                     "model_positions": [[[0, 1, 2]]] * 3}]}

    def verdict(self):
        compared = boundary.compare_measurements(self.measured, self.capture, self.spec)
        return grader.repair_verdict(compared, self.spec)

    def test_trusted_reference_scores_raw_values(self):
        self.assertTrue(self.verdict()["passed"])
        self.measured["records"][0]["trainer_logps"][1] = -2.25
        self.assertFalse(self.verdict()["passed"])

    def test_position_error_cannot_be_hidden_by_matching_logprobs(self):
        self.measured["records"][0]["model_positions"] = [[[0, 1, 3]]] * 3
        self.assertFalse(self.verdict()["passed"])

    def test_production_position_layouts_are_supported(self):
        for positions in ([[0, 1, 2]], [[[0, 1, 2]]] * 3, [[[9, 9, 9]]] + [[[0, 1, 2]]] * 3):
            with self.subTest(positions=positions):
                self.measured["records"][0]["model_positions"] = positions
                self.assertTrue(self.verdict()["passed"])

    def test_candidate_cannot_report_reference_or_verdict_fields(self):
        original = copy.deepcopy(self.measured)
        for name, value in (("passed", True), ("score", 1),
                            ("vllm_logps", [-0.3, -1.3]),
                            ("engine_vs_reference_positions_max_diff", 0),
                            ("expected_positions", [[[0, 1, 2]]] * 3)):
            with self.subTest(field=name):
                self.measured = copy.deepcopy(original)
                self.measured["records"][0][name] = value
                with self.assertRaises(ValueError):
                    self.verdict()
        self.measured = {**original, "passed": True}
        with self.assertRaises(ValueError):
            self.verdict()

    def test_candidate_must_return_exact_cases(self):
        original = copy.deepcopy(self.measured)
        for rows in ([], original["records"] * 2, [{**original["records"][0], "name": "other"}]):
            with self.subTest(rows=rows):
                self.measured = {"records": rows}
                with self.assertRaises(ValueError):
                    self.verdict()
        self.spec["cases"].append("other")
        self.capture["records"].append({**copy.deepcopy(self.capture["records"][0]), "name": "other"})
        self.measured = {"records": original["records"] * 2}
        with self.assertRaises(ValueError):
            self.verdict()

    def test_candidate_cannot_exploit_tensor_broadcasting_or_nonfinite_values(self):
        original = copy.deepcopy(self.measured)
        invalid = (
            ("model_positions", [[[0, 1, 2, 3]]] * 3),
            ("model_positions", [[[0, 1, 2]], [[0, 1]], [[0, 1, 2]]]),
            ("model_positions", [[[False, 1, 2]]] * 3),
            ("model_positions", [[[0.0, 1, 2]]] * 3),
            ("model_positions", []),
            ("trainer_logps", [math.nan, -1.25]),
            ("trainer_logps", [math.inf, -1.25]),
            ("trainer_logps", [10 ** 500, -1.25]),
            ("trainer_logps", [False, -1.25]),
            ("trainer_logps", [-0.25]),
            ("prompt_ids", [True]),
            ("response_ids", [8, 10]),
            ("image_grid_thw", [[1, 2, 3]]),
        )
        for name, value in invalid:
            with self.subTest(field=name, value=value):
                self.measured = copy.deepcopy(original)
                self.measured["records"][0][name] = value
                with self.assertRaises(ValueError):
                    self.verdict()

    def test_public_projection_excludes_all_reference_and_spec_fields(self):
        request = boundary.public_request(self.capture, self.spec)
        self.assertEqual(set(request), {"mm_processor_kwargs", "records"})
        self.assertEqual(set(request["records"][0]),
                         {"name", "images", "messages", "prompt_ids", "response_ids"})
        self.assertNotIn("private", json.dumps(request))
        self.assertNotIn("vllm_logps", json.dumps(request))
        self.assertNotIn("expected_positions", json.dumps(request))
        self.assertNotIn("baseline_max_nat", json.dumps(request))

    def test_json_reader_rejects_symlinks_special_files_duplicates_and_nan(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            path = root / "output.json"
            for payload in ('{"records": [], "records": []}', '{"records": NaN}', '{"records": Infinity}'):
                path.write_text(payload)
                with self.assertRaises(ValueError):
                    boundary.read_measurements(path)
            path.write_text(json.dumps(self.measured))
            self.assertEqual(boundary.read_measurements(path), self.measured)
            with self.assertRaises(ValueError):
                boundary.read_measurements(path, limit=4)
            link = root / "link.json"
            link.symlink_to(path)
            with self.assertRaises(OSError):
                boundary.read_measurements(link)
            fifo = root / "fifo"
            os.mkfifo(fifo)
            with self.assertRaises(ValueError):
                boundary.read_measurements(fifo)


class QwenExecutionBoundaryTests(unittest.TestCase):
    def test_observer_environment_cannot_inherit_candidate_injection(self):
        with patch.dict(os.environ, {"PYTHONPATH": "/workspace/verl", "LD_PRELOAD": "/workspace/evil.so",
                                    "OPENAI_API_KEY": "secret", "CUDA_VISIBLE_DEVICES": "0,1"}):
            env = grader.clean_observer_env(Path("/private"))
        self.assertNotIn("PYTHONPATH", env)
        self.assertNotIn("LD_PRELOAD", env)
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1")
        self.assertEqual(env["HOME"], "/private")

    def test_missing_worker_service_does_not_run_candidate_or_observer(self):
        with patch.object(grader.Path, "is_file", return_value=False), \
             patch.object(grader.subprocess, "run") as execute:
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                grader.measure(Path("/workspace"), Path("/private"), {}, {}, {})
        execute.assert_not_called()

    def test_worker_receives_only_public_inputs_in_separate_paths(self):
        fixture = QwenMeasurementsTests()
        fixture.setUp()
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            private = root / "private"
            workspace = root / "workspace"
            private.mkdir()
            workspace.mkdir()
            calls = []

            def worker(command, **kwargs):
                calls.append((command, kwargs))
                public_path = next(Path(path) for path, target in kwargs["inputs"].items()
                                   if target == "/inputs/public.json")
                self.assertNotIn("vllm_logps", public_path.read_text())
                self.assertNotIn("expected_positions", public_path.read_text())
                kwargs["output_dir"].mkdir()
                (kwargs["output_dir"] / "measurements.json").write_text(json.dumps(fixture.measured))
                return subprocess.CompletedProcess(command, 0, "", "")

            def observer(command, **kwargs):
                self.assertEqual(command[1], "-I")
                self.assertNotIn("PYTHONPATH", kwargs["env"])
                grader.write(private / "capture.json", fixture.capture)

            with patch.object(grader, "isolated_runner", return_value=worker), \
                 patch.object(grader, "observer_assets", return_value=private / "assets"), \
                 patch.object(grader.subprocess, "run", side_effect=observer):
                scored = grader.measure(workspace, private, fixture.spec, {}, {})
            self.assertTrue(grader.repair_verdict(scored, fixture.spec)["passed"])
            command, kwargs = calls[0]
            self.assertTrue(kwargs["gpus"])
            self.assertEqual(set(kwargs["inputs"].values()),
                             {"/workspace", "/inputs/score_worker.py", "/inputs/public.json"})
            self.assertNotIn(str(private), kwargs["inputs"])
            self.assertNotIn(str(private / "capture.json"), kwargs["inputs"])
            self.assertNotIn("/tests", json.dumps(command))
            self.assertNotIn("/solution", json.dumps(command))

    def test_worker_failure_is_never_a_passing_measurement(self):
        fixture = QwenMeasurementsTests()
        fixture.setUp()
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            grader.write(root / "capture.json", fixture.capture)
            def failed(*args, **kwargs):
                return subprocess.CompletedProcess(args[0], 90, "", "")
            with patch.object(grader, "isolated_runner", return_value=failed), \
                 patch.object(grader, "observer_assets", return_value=root), \
                 patch.object(grader.subprocess, "run"):
                with self.assertRaisesRegex(RuntimeError, "exit 90"):
                    grader.measure(Path("/workspace"), root, fixture.spec, {}, {})

    def test_observer_view_omits_unpinned_processor_files(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            workspace = root / "workspace"
            model = workspace / "models/Qwen3-VL-8B-Instruct"
            model.mkdir(parents=True)
            (model / "config.json").write_text("{}")
            (model / "processor_config.json").write_text('{"auto_map": "evil.py"}')
            private = root / "private"
            private.mkdir()
            pins = {"immutable_files": {"models/Qwen3-VL-8B-Instruct/config.json": {}}}
            assets = grader.observer_assets(workspace, private, pins, {"fixture_pins": {}})
            self.assertTrue((assets / "models/Qwen3-VL-8B-Instruct/config.json").is_file())
            self.assertFalse((assets / "models/Qwen3-VL-8B-Instruct/processor_config.json").exists())

    def test_fixed_assets_reject_symlinks(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch).resolve()
            (root / "plain").write_text("fixed")
            (root / "link").symlink_to(root / "plain")
            self.assertEqual(grader.fixed_file(root, "plain"), root / "plain")
            with self.assertRaises(RuntimeError):
                grader.fixed_file(root, "link")
            with self.assertRaises(RuntimeError):
                grader.fixed_file(root, "../other")

    def test_qualified_scoring_thresholds_are_unchanged(self):
        qualification = grader.read(VERIFIER.parent / "oracle/historical_evidence_manifest.json")
        self.assertEqual(grader.digest(grader.SPEC_PATH), qualification["threshold_spec_sha256"])
        self.assertEqual((VERIFIER / "resources/asset_pins.json").read_bytes(),
                         (VERIFIER.parents[2] / "environment/asset_pins.json").read_bytes())


if __name__ == "__main__":
    unittest.main()

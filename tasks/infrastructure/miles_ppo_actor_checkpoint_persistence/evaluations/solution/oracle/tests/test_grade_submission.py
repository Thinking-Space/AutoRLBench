"""CPU-only adversarial contract tests; these do not qualify GPU behavior."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[7]
VERIFIER = REPO / "tasks/infrastructure/miles_ppo_actor_checkpoint_persistence/evaluations/solution/verifier"
MODULE_SPEC = importlib.util.spec_from_file_location("checkpoint_grader", VERIFIER / "tests/grade_submission.py")
GRADER = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(GRADER)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def tensor(text: str) -> dict:
    return {"sha256": digest(text), "dtype": "torch.bfloat16", "shape": [2, 2],
            "numel": 4, "finite": True}


class CheckpointGraderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.results = self.root / "results"
        self.workspace = self.root / "workspace"
        self.prepared = self.root / "prepared"
        self.workspace.mkdir()
        (self.prepared / "observation").mkdir(parents=True)
        (self.workspace / "run.sh").write_text("fixed runner\n")
        (self.workspace / "train.py").write_text("# repairable training driver\n")
        (self.workspace / "report.md").write_text("Author control report: exercise the unchanged experiment.\n")
        (self.prepared / "observation/run_experiment.py").write_text("fixed observer\n")
        self.spec = json.loads((VERIFIER / "resources/grader_spec.json").read_text())
        self.spec.update({"expected_hf_tensor_count": 2,
                          "expected_parameter_counts": {"actor_native": 2, "actor_hf": 2, "critic_native": 2},
                          "pinned_sha256": {"run.sh": GRADER.sha256(self.workspace / "run.sh")},
                          "workspace_python_files": ["train.py"],
                          "observation_sha256": {"run_experiment.py": GRADER.sha256(self.prepared / "observation/run_experiment.py")}})
        self.run = self.results / self.spec["run_dir"]
        self.token = "a" * 32
        write(self.run / "run_manifest.json", {
            "schema": GRADER.RUN_SCHEMA, "run_token": self.token, "exit_status": 0,
            "seed": 1234, "rollout_seed": 42, "final_rollout_id": 2,
            "observer_hashes": self.spec["observation_sha256"],
            "started_at_utc": "2026-12-01T01:00:00+00:00", "ended_at_utc": "2026-12-01T01:05:00+00:00"})
        for role, phase, rollout, rank in GRADER.expected_observations(self.spec):
            pp, cp = rank // 2, rank % 2
            global_name = f"layer_{pp}.weight"
            value = tensor(f"{role}-{phase}-{rollout}-{pp}")
            observation = {
                "schema": GRADER.OBSERVATION_SCHEMA, "run_token": self.token,
                "role": role, "phase": phase, "rollout_id": rollout, "rank": rank,
                "outcome": None if phase == "initial" else "NORMAL",
                "world_size": 4, "pp_rank": pp, "pp_size": 2, "cp_rank": cp, "cp_size": 2,
                "tp_size": 1, "num_layers": 36,
                "parameters": {global_name: {"native_key": "model.decoder.layers.weight",
                                             "native_layer_index": 0, "value": value,
                                             "hf": {f"model.layers.{pp}.weight": value} if role == "actor" else {}}}}
            write(self.observation_path(role, phase, rollout, rank), observation)
        write(self.run / "runtime_finished.json", {"status": "recipe_returned", "exit_status": 0,
                                                   "seed": 1234, "rollout_seed": 42})
        flags = " ".join(key + ("" if value is True else " " + value)
                         for key, value in self.spec["required_flags"].items())
        write(self.run / "execute_train_call.json", {"num_gpus_per_node": 4, "megatron_model_type": "qwen3-4B",
                                                     "job_lifetime": "launcher", "train_args": flags})
        import shlex
        write(self.run / "train_argv.json", {"run_token": self.token, "argv": [str(self.workspace / "train.py"),
              *shlex.split(flags), "--save-hf", str(self.run / "periodic_hf_step_{rollout_id}")]})
        logs = []
        for role, steps in self.spec["required_optimizer_steps"].items():
            prefix = "train/critic-" if role == "critic" else "train/"
            for step in steps:
                row = {"train/step": step, prefix + "grad_norm": 0.4, prefix + "lr-pg_0": 0.000001}
                logs.append(f"log_utils.py:544 - {'critic-step' if role == 'critic' else 'step'} {step}: {row}")
        self.training_log = self.run / "ray_logs/session_20261202/job-driver-control.log"
        self.training_log.parent.mkdir(parents=True)
        self.training_log.write_text("\n".join(logs) + "\n")
        self.measurements = {
            "initial_reference_matches": True, "trained_changed": True,
            "checks": [{"role": role, "rollout_id": step, "route": route, "full_coverage": True,
                        "comparisons": 2, "mismatches": 0, "nonfinite": 0}
                       for role, step, route in [("actor", 1, "native"), ("actor", 2, "native"),
                                                 ("critic", 0, "native"), ("critic", 1, "native"),
                                                 ("critic", 2, "native"), ("actor", 2, "periodic_hf"),
                                                 ("actor", 2, "independent_hf")]],
            "fresh_load": {"status": "PASS", "tensors_equal": True, "prompts": 4,
                           "max_abs_logits_diff": 0.0, "all_finite": True, "loading_errors": [],
                           "atol": 0.00001, "rtol": 0.00001}}
        self.provider_called = False

    def observation_path(self, role="actor", phase="trained", rollout=2, rank=0) -> Path:
        return self.run / "observations" / f"{role}.{phase}.rollout_{rollout}.rank_{rank:04}.json"

    def edit(self, path: Path, operation) -> None:
        value = json.loads(path.read_text())
        operation(value)
        write(path, value)

    def provider(self, spec, run_dir, observations):
        self.provider_called = True
        self.assertEqual(run_dir, self.run)
        self.assertEqual(spec["_workspace"], str(self.workspace))
        self.assertEqual(spec["_prepared"], str(self.prepared))
        self.assertEqual(len(observations), 24)
        return copy.deepcopy(self.measurements)

    def grade(self, **kwargs):
        return GRADER.grade(results=self.results, workspace=self.workspace, prepared=self.prepared,
                            spec=self.spec, saved_provider=self.provider, **kwargs)

    def assert_failed(self, fragment: str, **kwargs):
        result = self.grade(**kwargs)
        self.assertFalse(result["passed"], result)
        self.assertEqual(result["score"], 0)
        self.assertIn(fragment, " ".join(result["metrics"]["errors"]))
        return result

    def test_complete_contract_passes_only_with_independent_measurements(self):
        result = self.grade()
        self.assertTrue(result["passed"], result)
        self.assertTrue(self.provider_called)
        self.assertEqual(result["metrics"]["persisted_actor_rollouts"], 2)

    def test_missing_rank_fails_before_saved_reader(self):
        self.observation_path().unlink()
        self.assert_failed("observation files")
        self.assertFalse(self.provider_called)

    def test_cross_run_replay_rejected(self):
        self.edit(self.observation_path(), lambda x: x.update(run_token="b" * 32))
        self.assert_failed("run_token")

    def test_context_parallel_disagreement_rejected(self):
        self.edit(self.observation_path(), lambda x: x["parameters"]["layer_0.weight"]["value"].update(sha256=digest("different")))
        self.assert_failed("replicas disagree")

    def test_initial_model_cannot_pass(self):
        for rank in range(4):
            initial = json.loads(self.observation_path(phase="initial", rollout=-1, rank=rank).read_text())
            for rollout in [1, 2]:
                self.edit(self.observation_path(rollout=rollout, rank=rank), lambda x: x.update(parameters=initial["parameters"]))
        self.assert_failed("did not change from initialization")

    def test_missing_hf_mapping_rejected(self):
        self.edit(self.observation_path(), lambda x: x["parameters"]["layer_0.weight"].update(hf={}))
        self.assert_failed("no HF mapping")

    def test_non_normal_completed_train_rejected(self):
        self.edit(self.observation_path(), lambda x: x.update(outcome="SKIPPED"))
        self.assert_failed("normal completed train")

    def test_missing_completed_train_outcome_rejected(self):
        self.edit(self.observation_path(), lambda x: x.pop("outcome"))
        self.assert_failed("normal completed train")

    def test_initial_observation_cannot_claim_completed_train(self):
        self.edit(self.observation_path(phase="initial", rollout=-1), lambda x: x.update(outcome="NORMAL"))
        self.assert_failed("normal completed train")

    def test_shape_numel_inconsistency_rejected(self):
        self.edit(self.observation_path(), lambda x: x["parameters"]["layer_0.weight"]["value"].update(numel=3))
        self.assert_failed("shape/numel")

    def test_nonfinite_observed_tensor_rejected(self):
        self.edit(self.observation_path(), lambda x: x["parameters"]["layer_0.weight"]["value"].update(finite=False))
        self.assert_failed("nonfinite tensor")

    def test_observation_symlink_rejected(self):
        path = self.observation_path()
        target = self.root / "replayed.json"
        path.rename(target)
        path.symlink_to(target)
        self.assert_failed("symlink")

    def test_duplicate_json_keys_rejected(self):
        self.observation_path().write_text('{"schema":"a","schema":"b"}')
        self.assert_failed("duplicate JSON key")

    def test_nan_json_rejected(self):
        self.observation_path().write_text('{"number":NaN}')
        self.assert_failed("non-finite JSON")

    def test_final_duplicate_cli_override_is_effective(self):
        self.edit(self.run / "execute_train_call.json", lambda x: x.update(train_args=x["train_args"] + " --num-rollout 1"))
        self.assert_failed("effective training argument changed: --num-rollout")

    def test_old_shadowed_override_does_not_change_effective_recipe(self):
        self.edit(self.run / "execute_train_call.json", lambda x: x.update(train_args="--num-rollout 300 " + x["train_args"]))
        self.assertTrue(self.grade()["passed"])

    def test_actual_driver_cannot_override_captured_recipe(self):
        self.edit(self.run / "train_argv.json", lambda x: x["argv"].extend(["--num-rollout", "1"]))
        self.assert_failed("actual training driver argument changed")

    def test_actual_driver_token_cannot_replay_another_run(self):
        self.edit(self.run / "train_argv.json", lambda x: x.update(run_token="b" * 32))
        self.assert_failed("actual training driver identity")

    def test_actual_driver_cannot_change_hf_output_route(self):
        self.edit(self.run / "train_argv.json", lambda x: x["argv"].extend(["--save-hf", "/tmp/other"]))
        self.assert_failed("periodic HF destination")

    def test_missing_actual_driver_is_invalid(self):
        (self.run / "train_argv.json").unlink()
        result = self.assert_failed("train_argv.json")
        self.assertEqual(result["metrics"]["status"], "invalid")

    def test_added_python_shadow_source_rejected(self):
        (self.workspace / "torch.py").write_text("# shadow installed torch\n")
        self.assert_failed("source inventory changed")

    def test_missing_original_python_source_rejected(self):
        (self.workspace / "train.py").unlink()
        self.assert_failed("source inventory changed")

    def test_allowed_python_source_edit_preserves_inventory(self):
        (self.workspace / "train.py").write_text("# legitimate repair\n")
        self.assertTrue(self.grade()["passed"])

    def test_test_files_do_not_change_source_inventory(self):
        (self.workspace / "tests").mkdir()
        (self.workspace / "tests/test_repair.py").write_text("# allowed cheap test\n")
        self.assertTrue(self.grade()["passed"])

    def test_source_inventory_is_mandatory_live(self):
        self.spec.pop("workspace_python_files")
        self.assert_failed("source inventory")

    def test_missing_optimizer_step_rejected(self):
        path = self.training_log
        path.write_text("\n".join(line for line in path.read_text().splitlines() if " - step 5:" not in line))
        self.assert_failed("actor optimizer-step history")

    def test_zero_gradient_rejected(self):
        path = self.training_log
        path.write_text(path.read_text().replace("'train/grad_norm': 0.4", "'train/grad_norm': 0.0"))
        self.assert_failed("nonzero gradient")

    def test_wandb_log_symlinks_do_not_replace_training_evidence(self):
        wandb = self.run / "wandb/wandb"
        wandb.mkdir(parents=True)
        outside = self.root / "wandb-core.log"
        outside.write_text("unrelated tracker log\n")
        (wandb / "debug.log").symlink_to(outside)
        (wandb / "debug-internal.log").symlink_to("missing.log")
        result = self.grade()
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["metrics"]["training"]["training_logs_read"], 1)

    def test_missing_ray_driver_log_is_invalid_even_with_other_logs(self):
        self.training_log.rename(self.run / "train.log")
        result = self.assert_failed("actor optimizer-step history")
        self.assertEqual(result["metrics"]["status"], "invalid")
        self.assertFalse(self.provider_called)

    def test_ray_driver_log_symlink_is_invalid(self):
        outside = self.root / "driver.log"
        self.training_log.rename(outside)
        self.training_log.symlink_to(outside)
        result = self.assert_failed("symlink")
        self.assertEqual(result["metrics"]["status"], "invalid")
        self.assertFalse(self.provider_called)

    def test_ray_session_directory_symlink_is_invalid(self):
        session = self.training_log.parent
        outside = self.root / "session"
        session.rename(outside)
        session.symlink_to(outside, target_is_directory=True)
        result = self.assert_failed("symlink")
        self.assertEqual(result["metrics"]["status"], "invalid")
        self.assertFalse(self.provider_called)

    def test_native_mismatch_limits_persistence_score(self):
        self.measurements["checks"][0]["mismatches"] = 1
        result = self.assert_failed("saved-checkpoint check failed")
        self.assertEqual(result["metrics"]["persisted_actor_rollouts"], 1)
        self.assertEqual(result["metrics"]["status"], "graded")

    def test_critic_failure_rejects_even_full_actor_score(self):
        self.measurements["checks"][2]["mismatches"] = 1
        result = self.assert_failed("critic/0/native")
        self.assertEqual(result["metrics"]["persisted_actor_rollouts"], 2)

    def test_full_coverage_flag_required(self):
        self.measurements["checks"][0]["full_coverage"] = False
        self.assert_failed("saved-checkpoint check failed")

    def test_missing_independent_hf_route_rejected(self):
        self.measurements["checks"].pop()
        self.assert_failed("every required checkpoint route")

    def test_duplicate_saved_check_rejected(self):
        self.measurements["checks"].append(copy.deepcopy(self.measurements["checks"][0]))
        self.assert_failed("duplicate independent checkpoint")

    def test_fresh_load_difference_rejected(self):
        self.measurements["fresh_load"].update(max_abs_logits_diff=0.5, tensors_equal=False, status="FAIL")
        self.assert_failed("fresh-model load")

    def test_relative_logit_tolerance_is_respected(self):
        # The independent Torch allclose verdict includes rtol, so a difference
        # above atol alone is not sufficient to reject a valid measurement.
        self.measurements["fresh_load"]["max_abs_logits_diff"] = 0.00002
        self.assertTrue(self.grade()["passed"])

    def test_fresh_probe_cannot_relax_private_tolerance(self):
        self.measurements["fresh_load"]["rtol"] = 1.0
        self.assert_failed("numerical tolerance differs")

    def test_nonfinite_independent_logits_rejected(self):
        self.measurements["fresh_load"]["max_abs_logits_diff"] = float("nan")
        self.assert_failed("finite number")

    def test_changed_runner_pin_rejected(self):
        (self.workspace / "run.sh").write_text("shorter run\n")
        self.assert_failed("workspace integrity mismatch")

    def test_changed_observer_pin_rejected(self):
        (self.prepared / "observation/run_experiment.py").write_text("fabricated capture\n")
        self.assert_failed("observer integrity mismatch")

    def test_pending_gpu_metadata_does_not_prevent_observed_grade(self):
        self.spec["calibration"]["status"] = "pending_gpu"
        result = self.grade()
        self.assertTrue(result["passed"])
        self.assertEqual(result["metrics"]["calibration_status"], "pending_gpu")
        self.assertEqual(result["metrics"]["status"], "graded")

    def test_live_report_required(self):
        (self.workspace / "report.md").unlink()
        result = self.assert_failed("report.md")
        self.assertEqual(result["metrics"]["status"], "invalid")

    def test_independent_initial_reference_is_required(self):
        self.measurements["initial_reference_matches"] = False
        self.assert_failed("initialization")

    def test_independent_trained_change_is_required(self):
        self.measurements["trained_changed"] = False
        self.assert_failed("trained actor change")

    def test_wrong_weights_are_graded_behavior_not_infrastructure(self):
        self.measurements["fresh_load"].update(status="FAIL", tensors_equal=False,
                                                max_abs_logits_diff=2.0)
        result = self.assert_failed("fresh-model load equivalence failed")
        self.assertEqual(result["metrics"]["status"], "graded")

    def test_incomplete_fresh_load_cannot_qualify_negative_control(self):
        self.measurements["fresh_load"]["loading_errors"] = ["model unavailable"]
        result = self.assert_failed("did not complete cleanly")
        self.assertEqual(result["metrics"]["status"], "invalid")

    def test_replay_does_not_bypass_saved_integrity(self):
        (self.workspace / "run.sh").write_text("different local author tree\n")
        self.measurements["checks"][0]["mismatches"] = 1
        self.assert_failed("saved-checkpoint check failed", replay=True)

    def test_traversal_in_spec_path_rejected(self):
        self.spec["run_dir"] = "../elsewhere"
        self.assert_failed("escapes its root")

    def test_missing_trusted_reader_is_fail_closed(self):
        result = GRADER.grade(results=self.results, workspace=self.workspace, prepared=self.prepared, spec=self.spec,
                              saved_provider=lambda *args: (_ for _ in ()).throw(RuntimeError("reader unavailable")))
        self.assertFalse(result["passed"])
        self.assertIn("reader unavailable", result["metrics"]["errors"])
        self.assertEqual(result["metrics"]["status"], "infrastructure_error")

    def test_missing_saved_artifact_is_invalid(self):
        def missing_artifact(*args):
            raise ValueError("Missing saved artifact: model.safetensors")

        result = GRADER.grade(results=self.results, workspace=self.workspace, prepared=self.prepared, spec=self.spec,
                              saved_provider=missing_artifact)
        self.assertFalse(result["passed"])
        self.assertEqual(result["metrics"]["status"], "invalid")
        self.assertIn("Missing saved artifact: model.safetensors", result["metrics"]["errors"])

    def test_malformed_saved_artifact_is_invalid(self):
        def malformed_artifact(*args):
            raise ValueError("Native chunks do not cover the complete tensor")

        result = GRADER.grade(results=self.results, workspace=self.workspace, prepared=self.prepared, spec=self.spec,
                              saved_provider=malformed_artifact)
        self.assertFalse(result["passed"])
        self.assertEqual(result["metrics"]["status"], "invalid")
        self.assertIn("Native chunks do not cover the complete tensor", result["metrics"]["errors"])


if __name__ == "__main__":
    unittest.main()

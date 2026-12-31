"""Check the required diagnosis and any supported secondary findings together."""
import unittest
from pathlib import Path

from autorlbench.issue_eval import engine
from autorlbench.issue_eval.schema import load_ground_truth

ROOT = Path(__file__).resolve().parents[1]


class IssueRubricTests(unittest.TestCase):
    def assert_secondary_finding(self, task, primary, secondary, mechanism_count):
        spec = load_ground_truth(task / "evaluations/issue/ground_truth.json", task.name)
        defect, = spec["defects"]
        required = [e for e in defect["target_entities"] if e["required"]]
        self.assertTrue(spec["entity_eval_applicable"])
        self.assertEqual(len(required), 1)
        self.assertIn(primary, required[0]["canonical_name"])
        self.assertEqual(len(defect["core_mechanism_checks"]), mechanism_count)
        optional = [e["canonical_name"] for e in defect["target_entities"] if not e["required"]]
        self.assertTrue(any(secondary in name for name in optional))
        self.assertIn(secondary, engine._entity_prompt(spec, ""))
        self.assertFalse(any(secondary in c["claim"] for c in spec["negative_checks"]))

    def test_format_errors_do_not_replace_training_diagnosis(self):
        self.assert_secondary_finding(
            ROOT / "tasks/infrastructure/verl_fsdp_microbatch_grad_reset",
            "forward_backward_batch", "gsm8k.py::compute_score", 2,
        )
        self.assert_secondary_finding(
            ROOT / "tasks/configuration/trl_grpo_checkpoint_temp_override",
            "_generate_single_turn", "train.py::extract_number", 1,
        )

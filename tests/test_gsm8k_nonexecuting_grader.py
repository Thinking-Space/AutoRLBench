"""GSM8K responses are text data even if they contain runnable code."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TASKS = (
    "verl_grpo_grouped_whiten_order",
    "verl_fsdp_bf16_master_weights",
    "verl_agent_loop_response_position_restart",
)


class Gsm8kNonExecutingGraderTests(unittest.TestCase):
    def test_code_responses_are_never_executed_and_unknown_rules_fail(self):
        for task in TASKS:
            with self.subTest(task=task), tempfile.TemporaryDirectory() as temporary:
                category = "algorithm" if task.startswith("verl_grpo_grouped") else "infrastructure"
                verifier = ROOT / "tasks" / category / task / "evaluations/solution/verifier"
                spec = importlib.util.spec_from_file_location(task, verifier / "tests/grade_submission.py")
                grader = importlib.util.module_from_spec(spec); spec.loader.exec_module(grader)
                sentinel = Path(temporary) / "executed"
                response = f"```python\nopen({str(sentinel)!r}, 'w').write('oops')\n```\n#### 42"
                self.assertTrue(grader.last_number_correct(response, "42"))
                self.assertFalse(sentinel.exists())
                self.assertEqual(set(grader.RULES), {"strict", "last_number"})
                settings = json.loads((verifier / "resources/grader_spec.json").read_text())
                settings["rule"] = "mbpp_exec"
                invalid = Path(temporary) / "invalid.json"
                invalid.write_text(json.dumps(settings))
                with self.assertRaisesRegex(ValueError, "non-executing"):
                    grader.load_spec(invalid)

    def test_validation_dump_must_cover_pinned_pairs_once(self):
        for task, step in (
            ("verl_grpo_grouped_whiten_order", 50),
            ("verl_fsdp_bf16_master_weights", 60),
            ("verl_agent_loop_response_position_restart", 60),
        ):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as temporary:
                root = ROOT / ("tasks/algorithm" if task.startswith("verl_grpo_grouped") else "tasks/infrastructure") / task
                verifier = root / "evaluations/solution/verifier"
                spec = importlib.util.spec_from_file_location(task + "_coverage", verifier / "tests/grade_submission.py")
                grader = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(grader)
                source = next((root / "workspace/results").rglob(f"{step}.jsonl"))
                rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
                for row in rows:
                    row["step"] = step
                dump = Path(temporary) / "validation.jsonl"

                def score(items):
                    dump.write_text("".join(json.dumps(row) + "\n" for row in items))
                    return grader.score_dump(
                        dump,
                        "last_number",
                        json.loads((verifier / "resources/grader_spec.json").read_text())[
                            "validation_pairs_sha256"
                        ],
                    )

                assert not score(rows)[3]
                duplicate = rows[:-1] + [rows[0]]
                assert score(duplicate)[3]

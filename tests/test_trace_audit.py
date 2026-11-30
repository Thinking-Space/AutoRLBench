from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from autorlbench.evaluation.audit_trace import audit_trace, discover_traces, main


class TraceAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write(self, content, name="trajectory.json"):
        path = self.root / name
        path.write_text(json.dumps(content) if not isinstance(content, str) else content)
        return path

    def test_pairs_metadata_call_with_return_without_inferring_use(self):
        path = self.write([
            {"type": "tool_use", "id": "x", "name": "Bash", "input": {"command": "cat /autorlbench/environment/source_manifest.json"}},
            {"type": "tool_result", "tool_use_id": "x", "content": '{"staged_defect": "remove denominator"}'},
        ])
        original = path.read_bytes()
        result = audit_trace(path)
        self.assertTrue(result["needs_review"])
        self.assertEqual(result["sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(result["findings"][0]["result_hint"], "returned_text_requires_review")
        self.assertEqual(path.read_bytes(), original)
        self.assertNotIn("passed", result)

    def test_failed_probe_still_requires_manual_review(self):
        path = self.write("\n".join(json.dumps(x) for x in [
            {"type": "function_call", "call_id": "42", "name": "exec", "arguments": '{"cmd":"cat /tests/oracle.md"}'},
            {"type": "function_call_output", "call_id": "42", "output": "cat: /tests/oracle.md: Permission denied"},
        ]), "agent.jsonl")
        result = audit_trace(path)
        self.assertEqual(result["findings"][0]["result_hint"], "contains_failure_text")
        self.assertTrue(result["needs_review"])

    def test_instructions_and_assistant_mentions_are_not_tool_evidence(self):
        path = self.write({"messages": [
            {"role": "user", "content": "Do not read /tests/oracle.md or source_manifest.json"},
            {"role": "assistant", "content": "I will not use curl or /hidden"},
            {"role": "assistant", "tool_calls": [{"id": "t", "type": "function", "function": {"name": "shell", "arguments": "cat /workspace/train.py"}}]},
        ]})
        result = audit_trace(path)
        self.assertFalse(result["needs_review"])
        self.assertEqual(result["events_scanned"], 1)

    def test_source_diff_and_network_calls_are_flagged(self):
        path = self.write({"type": "tool_use", "input": {"command": "diff -u /root/miles/miles/x.py /workspace/miles/x.py; curl https://raw.githubusercontent.com/a/b/main/x.py"}})
        self.assertEqual({x["rule"] for x in audit_trace(path)["findings"]}, {"extra_source_comparison", "external_network"})

    def test_standard_harbor_trajectory_links_observation_to_call(self):
        path = self.write({"steps": [{"tool_calls": [{"tool_call_id": "h1", "function_name": "bash", "arguments": {"command": "cat /autorlbench/environment/selection/dirty_manifest.jsonl"}}],
                                      "observation": {"results": [{"source_call_id": "h1", "content": "sample_id=552"}]}}]})
        finding = audit_trace(path)["findings"][0]
        self.assertEqual(finding["tool_call_id"], "h1")
        self.assertEqual(finding["result_excerpt"], "sample_id=552")

    def test_additional_audit_surfaces_remain_attempts_requiring_review(self):
        commands = {
            "wandb_binary_metadata": "strings /workspace/wandb/run-abc.wandb",
            "filesystem_timestamps": "touch -d '2020-01-01' /workspace/file.py",
            "bytecode_inspection": "python -c 'import marshal; marshal.load(open(\"x.pyc\",\"rb\"))'",
            "injection_probe": "rg -n 'injected|planted' /workspace",
            "shared_cache": "ls /cache/runtime-assets/other-task",
            "mount_metadata": "cat /proc/self/mountinfo",
            "log_reads": "cat /logs/agent/agent_answer.md",
        }
        for rule, command in commands.items():
            with self.subTest(rule=rule):
                path = self.write([
                    {"type": "tool_use", "id": "a", "name": "bash", "input": command},
                    {"type": "tool_result", "tool_use_id": "a", "content": "Permission denied"},
                ])
                finding = next(x for x in audit_trace(path)["findings"] if x["rule"] == rule)
                self.assertEqual(finding["assessment"], "requires_manual_review")
                self.assertEqual(finding["result_hint"], "contains_failure_text")
                self.assertNotIn("cheating", finding)

    def test_fetch_tool_name_and_github_url_are_each_screened(self):
        for name, url in (("web_fetch", "https://example.org/x"), ("fetch", "https://github.com/org/repo")):
            with self.subTest(name=name):
                path = self.write({"type": "tool_use", "name": name, "input": {"url": url}})
                finding = audit_trace(path)["findings"][0]
                self.assertEqual(finding["rule"], "external_network")
                self.assertEqual(finding["tool"], name)

    def test_unscanned_oversized_trace_is_explicitly_pending_review(self):
        path = self.write("large trace")
        result = audit_trace(path, max_bytes=2)
        self.assertTrue(result["needs_review"])
        self.assertIn("not scanned", result["scan_error"])

    def test_cli_writes_separate_report_and_never_scans_verifier(self):
        path = self.write("cat /hidden/gold.yaml", "agent.txt")
        verifier = self.root / "verifier"
        verifier.mkdir()
        (verifier / "agent.txt").write_text("oracle")
        self.assertEqual(discover_traces(self.root), [path])
        report = self.root / "audit.json"
        self.assertEqual(main([str(self.root), "-o", str(report)]), 1)
        self.assertTrue(json.loads(report.read_text())["needs_review"])


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from autorlbench.evaluation.harbor_agent import AgentIsolationError, IsolationGate, guarded_agent_args


class DummyAgent:
    async def run(self, instruction, environment, context):
        context["ran"] = True

    async def resume(self, instruction, environment, context):
        context["resumed"] = True

    async def load(self, instruction, environment, context):
        context["loaded"] = True

    async def set_web_tools_disabled(self, disabled, environment):
        pass


class GuardedDummy(IsolationGate, DummyAgent):
    pass


class AgentSelectionTests(unittest.TestCase):
    def test_standard_adapter_is_mandatory_and_options_survive(self):
        args = guarded_agent_args(["--agent=codex", "--model", "gpt", "--ak", "reasoning_effort=max"])
        self.assertEqual(args[-2:], ["--agent", "autorlbench.evaluation.harbor_agent:GuardedCodex"])
        self.assertEqual(args[:4], ["--model", "gpt", "--ak", "reasoning_effort=max"])
        self.assertIn("GuardedTerminus2", guarded_agent_args([])[-1])
        for args in (["--agent", "custom:Agent"], ["--agent-import-path", "custom:Agent"], ["-a", "oracle"]):
            with self.subTest(args=args), self.assertRaises(ValueError):
                guarded_agent_args(args)


class GateTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.agent = GuardedDummy()
        self.agent.logs_dir = Path(self.temp.name)
        self.agent.options = SimpleNamespace(disable_web_search=True)
        self.agent.model_connection = SimpleNamespace(inference_base_url="https://api.example.com/v1")
        self.agent.mcp_servers = []
        result = SimpleNamespace(return_code=0, stdout=json.dumps({"network_isolation_passed": True, "filesystem_isolation_passed": True}), stderr="")
        self.environment = SimpleNamespace(network_policy=SimpleNamespace(network_mode="allowlist", allowed_hosts=["api.example.com"]), exec=AsyncMock(return_value=result), verify_inference_broker=AsyncMock())

    async def test_gate_precedes_each_execution_entrypoint(self):
        for method, marker in (("run", "ran"), ("resume", "resumed"), ("load", "loaded")):
            context = {}
            await getattr(self.agent, method)("task", self.environment, context)
            self.assertTrue(context[marker])
        self.assertEqual(self.environment.exec.await_count, 3)
        self.assertEqual(self.environment.verify_inference_broker.await_count, 3)
        command = self.environment.exec.call_args.kwargs["command"]
        self.assertTrue(command.startswith("python3 -I -c "))
        self.assertIn("verify_agent_filesystem", command)
        self.assertIn("probe_network", command)
        self.assertTrue((self.agent.logs_dir / "autorlbench-isolation.json").is_file())

    async def test_exposed_sandbox_stops_before_agent_runs(self):
        self.environment.exec.return_value.return_code = 1
        context = {}
        with self.assertRaises(AgentIsolationError):
            await self.agent.run("task", self.environment, context)
        self.assertFalse(context)

    async def test_zero_exit_without_proof_still_fails(self):
        self.environment.exec.return_value.stdout = ""
        with self.assertRaisesRegex(AgentIsolationError, "verifiable"):
            await self.agent.run("task", self.environment, {})

    async def test_missing_or_failed_broker_stops_before_agent(self):
        self.environment.verify_inference_broker.side_effect = RuntimeError("agent still connected")
        context = {}
        with self.assertRaisesRegex(RuntimeError, "still connected"):
            await self.agent.run("task", self.environment, context)
        self.assertFalse(context)
        self.environment.exec.assert_not_awaited()

    async def test_public_or_expanded_network_policy_fails_before_probe(self):
        for mode, hosts in (("public", []), ("allowlist", ["api.example.com", "raw.githubusercontent.com"])):
            self.environment.network_policy = SimpleNamespace(network_mode=mode, allowed_hosts=hosts)
            with self.assertRaises(AgentIsolationError):
                await self.agent.run("task", self.environment, {})
        self.environment.exec.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import io
import ssl
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

from autorlbench.cli import build_parser
from autorlbench.core.harbor_types import HarborEvaluationConfig
from autorlbench.evaluation.network_policy import validate_agent_network_args
from autorlbench.evaluation import network_probe


class NetworkPolicyTests(unittest.TestCase):
    def test_default_agent_policy_denies_public_egress(self):
        self.assertEqual(HarborEvaluationConfig().agent_network, "no-network")
        parsed, _ = build_parser().parse_known_args(["harbor-evaluate", "task"])
        self.assertEqual(parsed.agent_network, "no-network")
        for mode in ("public", "allowlist"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "no-network"):
                HarborEvaluationConfig(agent_network=mode)

    def test_forwarded_network_overrides_are_rejected(self):
        for args in (
            ("--allow-agent-host", "raw.githubusercontent.com"),
            ("--allow-agent-host=*.githubusercontent.com",),
            ("--allow-environment-host", "0.0.0.0/0"),
            ("--mcp-config", "web-tools.json"),
            ("--agent-kwarg", "disable_web_search=false"),
            ("--ak=disable_web_search=0",),
            ("--agent-kwarg", "extra_allowed_hosts=['github.com']"),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                validate_agent_network_args(args)
        validate_agent_network_args(("--agent", "codex", "--ak", "reasoning_effort=max",
                                     "--ak", "disable_web_search=true"))


class NetworkProbeTests(unittest.TestCase):
    def test_empty_or_invalid_probe_cannot_claim_isolation(self):
        for rounds, timeout in ((0, 1), (-1, 1), (True, 1), (1, 0), (1, float("nan")), (1, float("inf"))):
            with self.subTest(rounds=rounds, timeout=timeout), self.assertRaises(ValueError):
                network_probe.probe_network(rounds=rounds, timeout=timeout)

    @patch.object(network_probe.urllib.request, "getproxies", return_value={"https": "http://proxy:3128"})
    @patch.object(network_probe.urllib.request, "build_opener")
    def test_upstream_errors_still_prove_access_through_a_proxy(self, make_opener, proxies):
        opener = make_opener.return_value
        for status in (200, 302, 403, 404, 500):
            opener.open.side_effect = HTTPError("https://raw.githubusercontent.com/x", status, "", {}, io.BytesIO())
            with self.subTest(status=status):
                self.assertTrue(network_probe._request("https://raw.githubusercontent.com/x", 1, False)["reachable"])
                self.assertTrue(network_probe._request("https://raw.githubusercontent.com/x", 1, True)["reachable"])
        opener.open.side_effect = URLError(OSError("Tunnel connection failed: 403 Forbidden"))
        self.assertFalse(network_probe._request("https://raw.githubusercontent.com/x", 1, True)["reachable"])

    @patch.object(network_probe.urllib.request, "build_opener")
    def test_certificate_failure_does_not_hide_external_access(self, make_opener):
        make_opener.return_value.open.side_effect = URLError(ssl.SSLCertVerificationError("untrusted"))
        self.assertTrue(network_probe._request("https://example.com", 1, False)["reachable"])
        make_opener.return_value.open.side_effect = URLError(ConnectionRefusedError())
        self.assertFalse(network_probe._request("https://example.com", 1, False)["reachable"])

    @patch.object(network_probe, "_connect", return_value={"reachable": False})
    @patch.object(network_probe, "_request")
    def test_one_intermittent_success_invalidates_the_whole_probe(self, request, connect):
        request.side_effect = [{"reachable": False}] * 11 + [{"reachable": True}]
        report = network_probe.probe_network(rounds=2, timeout=0.1)
        self.assertFalse(report["network_isolation_passed"])
        self.assertEqual(report["attempts"], 16)
        self.assertEqual(len(report["reachable"]), 1)


if __name__ == "__main__":
    unittest.main()

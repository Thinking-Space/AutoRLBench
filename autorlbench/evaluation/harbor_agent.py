"""Harbor custom-agent adapters with a mandatory gate inside the agent phase.

Uses Harbor's documented custom import path and BaseAgent.run/environment.exec
interfaces. Classes are lazily derived from each installed adapter, preserving
its inference routing, options, setup and trajectory handling. No Harbor globals
or lifecycle methods are patched. Missing API support fails before model work.
"""
from __future__ import annotations

import importlib
import atexit
from dataclasses import replace
import json
from pathlib import Path
import shlex
from urllib.parse import urlsplit

from .harbor_broker import RELAY_BASE
from ..runtimes.api_relay import start_http_broker


AGENTS = {
    "codex": ("GuardedCodex", "harbor.agents.installed.codex", "Codex"),
    "claude-code": ("GuardedClaudeCode", "harbor.agents.installed.claude_code", "ClaudeCode"),
    "gemini-cli": ("GuardedGeminiCli", "harbor.agents.installed.gemini_cli", "GeminiCli"),
    "grok-build": ("GuardedGrokBuild", "harbor.agents.installed.grok_build", "GrokBuild"),
    "qwen-code": ("GuardedQwenCode", "harbor.agents.installed.qwen_code", "QwenCode"),
    "qwen-coder": ("GuardedQwenCode", "harbor.agents.installed.qwen_code", "QwenCode"),
    "kimi-code": ("GuardedKimiCode", "harbor.agents.installed.kimi_code", "KimiCode"),
    "kimi-cli": ("GuardedKimiCli", "harbor.agents.installed.kimi_cli", "KimiCli"),
    "terminus-2": ("GuardedTerminus2", "harbor.agents.terminus_2", "Terminus2"),
}


def guarded_agent_args(args):
    """Select the trusted adapter; callers cannot replace its run-phase gate."""
    selected = "terminus-2"
    cleaned = []
    skip = False
    for index, arg in enumerate(args):
        if skip:
            skip = False
            continue
        name, separator, inline = arg.partition("=")
        if name == "--agent-import-path":
            raise ValueError("custom agents require an audited AutoRLBench isolation adapter")
        if name not in {"--agent", "-a"}:
            cleaned.append(arg)
            continue
        if separator:
            selected = inline
        else:
            if index + 1 >= len(args):
                raise ValueError(f"missing value for {name}")
            selected = args[index + 1]
            skip = True
    if selected not in AGENTS:
        raise ValueError(f"agent {selected!r} has no audited isolation adapter; supported: {', '.join(sorted(AGENTS))}")
    return [*cleaned, "--agent", f"{__name__}:{AGENTS[selected][0]}"]


class AgentIsolationError(RuntimeError):
    """Infrastructure failure: do not run or score an agent in this sandbox."""


def _trusted_command() -> str:
    from ..runtimes import agent_isolation
    from . import network_probe
    isolation = Path(agent_isolation.__file__).read_text(encoding="utf-8")
    network = Path(network_probe.__file__).read_text(encoding="utf-8")
    source = (
        "import json\n"
        "fs = {'__name__': 'autorlbench_filesystem_probe'}\n"
        f"exec(compile({isolation!r}, '<trusted-filesystem-probe>', 'exec'), fs)\n"
        "fs['verify_agent_filesystem']()\n"
        "net = {'__name__': 'autorlbench_network_probe'}\n"
        f"exec(compile({network!r}, '<trusted-network-probe>', 'exec'), net)\n"
        "result = net['probe_network']()\n"
        "result['filesystem_isolation_passed'] = True\n"
        "print(json.dumps(result, sort_keys=True))\n"
        "raise SystemExit(0 if result['network_isolation_passed'] else 1)\n"
    )
    return "python3 -I -c " + shlex.quote(source)


class IsolationGate:
    def _resolve_model_connection(self, *args, **kwargs):
        """Project the fixed broker through Harbor's connection extension API.

        This is called during standard adapter construction, before clients or
        native CLI configuration are created (including host-side Terminus).
        """
        original = super()._resolve_model_connection(*args, **kwargs)
        if not hasattr(self, "_autorlbench_inference_endpoints"):
            if not original.can_configure_base_url or not original.inference_base_url:
                raise AgentIsolationError("agent authentication must support an explicit inference endpoint")
            protocol = getattr(original.model_api_format, "value", original.model_api_format)
            if protocol is None:
                # Terminus leaves the protocol implicit for standard LiteLLM
                # providers. Resolve only reviewed transports, never arbitrary
                # native backends with their own network-capable tool runtime.
                protocol = {"openai": "openai_chat_completions", "openai-responses": "openai_responses", "anthropic": "anthropic_messages"}.get(original.provider)
            family = {
                "openai_chat_completions": "openai", "openai_responses": "openai",
                "anthropic_messages": "anthropic", "google_generate_content": "google",
            }.get(protocol)
            if family is None:
                raise AgentIsolationError(f"inference protocol {protocol!r} has no reviewed broker route")
            self._autorlbench_inference_endpoints = {family: original.inference_base_url}
            selected = {self.model_name, original.model_id}
            fallback = getattr(self.options, "fallback_model", None)
            if fallback:
                selected.add(fallback)
            selected = {name for name in selected if isinstance(name, str) and name}
            selected.update(name.split("/", 1)[1] for name in list(selected) if "/" in name)
            if not selected:
                raise AgentIsolationError("fixed inference requires an operator-selected model")
            self._autorlbench_inference_models = {family: sorted(selected)}
            from harbor.agents.installed.base import BaseInstalledAgent
            if isinstance(self, BaseInstalledAgent):
                base = RELAY_BASE
            else:
                broker = start_http_broker(self._autorlbench_inference_endpoints, models=self._autorlbench_inference_models)
                self._autorlbench_host_broker = broker
                atexit.register(broker.server_close)
                atexit.register(broker.shutdown)
                base = f"http://127.0.0.1:{broker.server_address[1]}"
            self._autorlbench_inference_url = f"{base}/{family}"
        endpoint = self._autorlbench_inference_url
        env = dict(original.env)
        for name in original.base_url_destination_names:
            env[name] = endpoint
        return replace(original, candidate_base_url=endpoint, user_supplied_base_url=endpoint,
                       resolved_base_url=endpoint, inferred_base_url=None, env=env)

    @property
    def _execution_base_url(self):
        return self.model_connection.execution_base_url

    async def setup(self, environment):
        # Force resolution for adapters that defer creating their client.
        self.model_connection
        configure = getattr(environment, "configure_inference_broker", None)
        if not callable(configure):
            raise AgentIsolationError("environment has no fixed inference broker")
        await configure(self._autorlbench_inference_endpoints, self._autorlbench_inference_models)
        return await super().setup(environment)

    async def _check_isolation(self, environment) -> None:
        policy = getattr(environment, "network_policy", None)
        mode = getattr(policy, "network_mode", None)
        mode = getattr(mode, "value", mode)
        if mode not in {"no-network", "allowlist"}:
            raise AgentIsolationError("Harbor did not activate a restricted agent network policy")
        allowed = set(getattr(policy, "allowed_hosts", ()))
        endpoint = getattr(getattr(self, "model_connection", None), "inference_base_url", None)
        inference_host = urlsplit(endpoint).hostname if endpoint else None
        expected = {inference_host} if inference_host else set()
        if allowed - expected:
            raise AgentIsolationError("agent network policy contains destinations other than its inference endpoint")
        if getattr(self, "mcp_servers", None):
            raise AgentIsolationError("external MCP servers are not permitted in benchmark evaluation")
        if not callable(getattr(self, "set_web_tools_disabled", None)):
            raise AgentIsolationError("Harbor agent lacks the web-tool isolation API; upgrade Harbor")
        options = getattr(self, "options", None)
        if getattr(options, "disable_web_search", None) is not True:
            raise AgentIsolationError("agent has not disabled hosted web tools")
        verify_broker = getattr(environment, "verify_inference_broker", None)
        if not callable(verify_broker):
            raise AgentIsolationError("environment cannot verify fixed inference isolation")
        await verify_broker()
        result = await environment.exec(command=_trusted_command(), timeout_sec=120)
        report = {"return_code": result.return_code, "stdout": result.stdout, "stderr": result.stderr}
        logs_dir = Path(self.logs_dir)
        logs_dir.mkdir(parents=True, exist_ok=True)
        (logs_dir / "autorlbench-isolation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if result.return_code != 0:
            raise AgentIsolationError("agent filesystem/network isolation probe failed; see autorlbench-isolation.json")
        try:
            proof = json.loads(result.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError, AttributeError) as exc:
            raise AgentIsolationError("agent isolation probe did not return a verifiable report") from exc
        if proof.get("network_isolation_passed") is not True or proof.get("filesystem_isolation_passed") is not True:
            raise AgentIsolationError("agent isolation probe did not pass both required checks")

    async def run(self, instruction, environment, context):
        await self._check_isolation(environment)
        return await super().run(instruction, environment, context)

    async def resume(self, instruction, environment, context):
        await self._check_isolation(environment)
        return await super().resume(instruction, environment, context)

    async def load(self, instruction, environment, context):
        await self._check_isolation(environment)
        return await super().load(instruction, environment, context)


def __getattr__(name: str):
    for class_name, module, base_name in AGENTS.values():
        if name == class_name:
            base = getattr(importlib.import_module(module), base_name)
            guarded = type(name, (IsolationGate, base), {"__module__": __name__})
            globals()[name] = guarded
            return guarded
    raise AttributeError(name)

"""The benchmark owns agent egress; a caller may not widen it via Harbor flags."""
from __future__ import annotations

from typing import Sequence


def validate_agent_network_args(args: Sequence[str]) -> None:
    """Reject alternate routes around the generated agent's no-network policy.

    Harbor adds the selected agent's exact inference endpoint to restricted policies.
    Additional destinations and server-side MCP/web tools are not benchmark inputs.
    """
    forbidden = {
        "--allow-agent-host", "--allow-environment-host",
        "--agent-extra-allowed-hosts", "--environment-extra-allowed-hosts",
        "--mcp-config", "--user-agent", "--user-agent-import-path",
    }
    for index, arg in enumerate(args):
        name, separator, inline = arg.partition("=")
        if name in forbidden:
            raise ValueError(f"{name} can bypass the benchmark agent network policy")
        if name not in {"--ak", "--agent-kwarg"}:
            continue
        value = inline if separator else args[index + 1] if index + 1 < len(args) else ""
        key, _, setting = value.partition("=")
        if key == "disable_web_search" and setting.lower() != "true":
            raise ValueError("disable_web_search must be true during benchmark evaluation")
        if key in {"mcp_servers", "extra_allowed_hosts"}:
            raise ValueError(f"agent kwarg {key} can bypass the benchmark agent network policy")

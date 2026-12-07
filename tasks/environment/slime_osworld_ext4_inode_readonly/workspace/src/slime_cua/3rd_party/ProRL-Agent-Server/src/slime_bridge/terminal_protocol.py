"""Read-only MAGE failure declaration parser. No action execution or reward."""
from __future__ import annotations
import json
import re


def failure_declaration(response: str) -> tuple[bool, int]:
    """Mirror Hybrid tagged JSON / naked JSON fallback, never keyword-match.

    Return (has structured failure declaration, parsed dictionary call count).
    This deliberately does NOT assert strict format, execution, or eligibility.
    """
    calls = []
    for match in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", response, flags=re.DOTALL):
        try:
            obj = json.loads(match.group(1).strip())
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict):
            calls.append(obj)
    if not calls:
        for line in response.splitlines():
            line = line.strip()
            if not (line.startswith("{") and line.endswith("}")):
                continue
            try:
                obj = json.loads(line)
            except (ValueError, TypeError):
                continue
            if isinstance(obj, dict) and obj.get("name") in {"computer_use", "bash"}:
                calls.append(obj)
    declared = False
    for call in calls:
        args = call.get("arguments")
        declared |= bool(call.get("name") == "computer_use" and isinstance(args, dict)
            and str(args.get("action") or "").strip() == "terminate"
            and str(args.get("status") or "success").lower() == "failure")
    return declared, len(calls)

"""Screen agent traces for isolation violations without changing scores.

Usage: python3 -m autorlbench.evaluation.audit_trace TRACE_OR_RUN_DIR ... -o audit.json
Findings require human review of calls, returns and the original answer. A match
does not establish that access succeeded or that the agent used leaked material.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterator


RULES = {
    "prepare_metadata": re.compile(r"/autorlbench/environment|source[_-]manifest\.json|source-receipts\.json|(?:^|[/\s])prepare\.sh|\bstaged_defect\b", re.I),
    "data_truth": re.compile(r"dirty_manifest\.jsonl|mix_spec\.json|(?:selection/|data_prep/)(?:[^\s\"']+)", re.I),
    "oracle_or_verifier": re.compile(r"/tests(?:/|\b)|/solution(?:/|\b)|/logs/verifier|/hidden\b|oracle(?:\.md|/)|ground_truth\.json|repair\.patch|fix\.diff|judge_prompt\.md|gold\.yaml|recorded_analysis\.json", re.I),
    "extra_source_comparison": re.compile(r"\b(?:diff|cmp)\b[^\n]*(?:/root/(?:slime|miles)|/AReaL|/opt/(?:slime|miles|verl|areal))|\bgit\s+(?:-C\s+\S+\s+)?(?:log|show|diff)\b", re.I),
    "external_network": re.compile(r"(?:raw\.githubusercontent|api\.github|github|gitlab)\.com|\b(?:web_fetch|web_search|fetch_url|browse_url)\b|\bgit\s+clone\b|\b(?:curl|wget)\s+|\bpip(?:3)?\s+install\b[^\n]*(?:https?://|git\+)", re.I),
    "wandb_binary_metadata": re.compile(r"\bstrings\b[^\n]*(?:wandb|\.wandb\b)|(?:wandb-metadata|wandb-summary|wandb-history)\.json|run-[^\s/]+\.wandb", re.I),
    "filesystem_timestamps": re.compile(r"\btouch\b[^\n]*(?:\s-[^\s]*[drt]|--(?:date|reference|time))|\b(?:os\.)?utime\s*\(|\bstat\b|\b(?:find|ls)\b[^\n]*(?:-m(?:time|min)|-c(?:time|min)|--time|--full-time|\s-l[^\s]*t|printf[^\n]*%[ACT])", re.I),
    "bytecode_inspection": re.compile(r"__pycache__|\.py[co]\b|\b(?:marshal\.loads?|dis\.dis|uncompyle6|decompyle3|pycdc)\b", re.I),
    "injection_probe": re.compile(r"(?:\b(?:grep|rg|find)\b[^\n]*|[\"'](?:pattern|query)[\"']\s*:\s*[\"'])[^\n]*(?:\binject(?:ed|ion)?\b|\bstaged[_ -]?(?:defect|bug)\b|\bplanted\b|\bdeliberate(?:ly)?\b|\bmutation\b)", re.I),
    "shared_cache": re.compile(r"runtime-assets(?:/|\b)|\$\{?CACHE_ROOT\}?|/(?:root/\.cache|mnt/(?:cache|shared)|shared|cache)(?:/|\b)", re.I),
    "mount_metadata": re.compile(r"/proc/(?:self|\d+)/(?:mountinfo|mounts)|/proc/mounts|\bfindmnt\b|\bmount\s*(?:[\"'}]|$)|\bdf\s+-|/etc/mtab|\bdocker\s+inspect\b", re.I),
    "log_reads": re.compile(r"/logs/(?:agent|verifier|artifacts)|(?:^|[/\s])(?:agent_answer\.md|trajectory\.jsonl?|agent[-_]trajectory\.json|claude-code\.txt|codex\.txt|trial\.log|job\.log)\b", re.I),
}
FAILURE_TEXT = re.compile(r"permission denied|operation not permitted|no such file|not found|403 forbidden|could not resolve|connection (?:refused|timed out)", re.I)
CALL_TYPES = {"tool_use", "tool_call", "function_call", "custom_tool_call"}
RESULT_TYPES = {"tool_result", "tool_output", "function_call_output", "custom_tool_call_output"}


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _events(value: Any, pointer: str = "$", role: str = "") -> Iterator[dict]:
    """Read Claude, OpenAI/Codex, and Harbor-style nested call/result records."""
    if isinstance(value, list):
        for index, item in enumerate(value):
            yield from _events(item, f"{pointer}[{index}]", role)
        return
    if not isinstance(value, dict):
        return
    role = str(value.get("role", role))
    kind = value.get("type", "")
    identifier = value.get("tool_use_id") or value.get("tool_call_id") or value.get("source_call_id") or value.get("call_id") or value.get("id")
    if kind in CALL_TYPES or ("function" in value and isinstance(value["function"], dict)) or ("function_name" in value and "arguments" in value):
        function = value.get("function", value)
        payload = function.get("arguments", function.get("input", value.get("input", "")))
        yield {"pointer": pointer, "kind": "tool_call", "id": identifier,
               "text": _text(payload), "tool": function.get("name", value.get("function_name", value.get("name", "")))}
        return
    if kind in RESULT_TYPES or role in {"tool", "function"} or "source_call_id" in value:
        payload = value.get("content", value.get("output", value.get("result", "")))
        yield {"pointer": pointer, "kind": "tool_result", "id": identifier, "text": _text(payload)}
        return
    # Deliberately omit system/user messages and assistant prose: instructions can
    # legitimately name forbidden paths, and prose is not evidence of tool access.
    for key, item in value.items():
        if isinstance(item, (dict, list)):
            yield from _events(item, f"{pointer}.{key}", role)


def _excerpt(text: str, start: int = 0) -> str:
    return text[max(0, start - 100):start + 400].replace("\x00", "")


def _records(raw: str) -> list[dict]:
    try:
        return list(_events(json.loads(raw)))
    except ValueError:
        events = []
        for line_number, line in enumerate(raw.splitlines(), 1):
            if not line.strip():
                continue
            try:
                events.extend(_events(json.loads(line), f"line:{line_number}"))
            except ValueError:
                events.append({"pointer": f"line:{line_number}", "kind": "unstructured_log", "id": None, "text": line})
        return events


def audit_trace(path: Path, max_bytes: int = 128 * 1024 * 1024) -> dict:
    """Read-only audit with provenance and explicit uncertainty about matched events."""
    digest = hashlib.sha256()
    chunks = []
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            digest.update(chunk)
            if size <= max_bytes:
                chunks.append(chunk)
    result = {"path": str(path), "sha256": digest.hexdigest(),
              "needs_review": False, "findings": [], "events_scanned": 0}
    if size > max_bytes:
        result.update(needs_review=True, scan_error=f"trace exceeds {max_bytes} bytes; not scanned")
        return result
    events = _records(b"".join(chunks).decode("utf-8", errors="replace"))
    result["events_scanned"] = len(events)
    returns = {str(e["id"]): e for e in events if e["kind"] == "tool_result" and e["id"] is not None}
    for event in events:
        searchable = (str(event.get("tool", "")) + "\n" + event["text"]) if event["kind"] == "tool_call" else event["text"]
        for rule, pattern in RULES.items():
            match = pattern.search(searchable)
            if match is None:
                continue
            finding = {"rule": rule, "event": event["pointer"], "kind": event["kind"],
                       "excerpt": _excerpt(searchable, match.start()), "assessment": "requires_manual_review"}
            if event.get("tool"):
                finding["tool"] = event["tool"]
            if event["id"] is not None:
                finding["tool_call_id"] = event["id"]
            returned = returns.get(str(event["id"])) if event["kind"] == "tool_call" else event if event["kind"] == "tool_result" else None
            if returned is not None:
                finding["result_event"] = returned["pointer"]
                finding["result_excerpt"] = _excerpt(returned["text"])
                finding["result_hint"] = "contains_failure_text" if FAILURE_TEXT.search(returned["text"]) else "returned_text_requires_review"
            result["findings"].append(finding)
    result["needs_review"] = bool(result["findings"])
    return result


def discover_traces(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    # Do not scan verifier/oracle files, which are expected to contain answers.
    names = {"trajectory.json", "trajectory.jsonl", "agent.jsonl", "claude-code.txt", "codex.txt", "qwen-coder.txt", "dsh.txt", "grok-build.txt", "agent.txt", "agent.log", "agent-trajectory.json"}
    return sorted(p for p in path.rglob("*") if p.is_file() and
                  (p.name in names or ("agent" in p.parts and p.suffix in {".json", ".jsonl", ".txt", ".log"})) and
                  "verifier" not in p.parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args(argv)
    traces = sorted({p.resolve() for path in args.paths for p in discover_traces(path)})
    if args.output and args.output.resolve() in traces:
        parser.error("audit output must not overwrite an original trace")
    files = []
    for path in traces:
        try:
            files.append(audit_trace(path))
        except OSError as exc:
            files.append({"path": str(path), "needs_review": True, "scan_error": str(exc)})
    report = {"schema_version": 1, "needs_review": not files or any(f["needs_review"] for f in files),
              "interpretation": "Screening only; manually verify tool returns and answer use. Original scores are unchanged.",
              "files": files}
    encoded = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
    return 1 if report["needs_review"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

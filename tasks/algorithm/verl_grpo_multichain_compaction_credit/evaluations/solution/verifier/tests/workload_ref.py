"""Deterministic multi-turn incident log-triage workload for compaction RL (no ML deps)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import random
import re
from typing import Any

SYSTEM_PROMPT = (
    "You are an incident triage engineer. Use the `log_inspector` tool to trace a production "
    "incident across service logs and identify its exact `trace_id`, `shard_id`, and `fault_code`.\n"
    "Follow trace IDs, worker dispatch logs, and shard keys across logs as needed. If your context "
    "is compacted, preserve all verified IDs (`trace_id`, `shard_id`) and the remaining log filename "
    "in your handoff summary.\n"
    "When finished, respond with a single JSON object:\n"
    '{"trace_id": "<tr-...>", "shard_id": "<sh-...>", "fault_code": "<ERR_...>"}\n'
    "Do not call any tool in your final answer turn."
)

COMPACTION_PROMPT = (
    "Context window limit reached. Write a brief handoff note summarizing what you have found "
    "so far and what remains to be checked. Do not call tools in this summary turn."
)

FAULT_CODES = (
    "ERR_QUORUM_412",
    "ERR_LEASE_503",
    "ERR_CHECKSUM_409",
    "ERR_FENCE_423",
    "ERR_WAL_507",
    "ERR_REPLICA_504",
    "ERR_EPOCH_428",
    "ERR_COMMIT_502",
)

SERVICES = ("auth", "billing", "catalog", "dispatch", "ingest", "ledger", "notify", "search")


@dataclass(frozen=True)
class TriageCase:
    case_id: str
    split: str
    slice_name: str  # "short" (single-chain) or "multi_hop" (triggers compaction)
    seed: int
    question: str
    logs: dict[str, str]
    expected_trace_id: str
    expected_shard_id: str
    expected_fault_code: str


def _case_seed(split: str, index: int) -> int:
    digest = hashlib.sha256(f"log-triage:{split}:{index}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _noise_lines(rng: random.Random, service: str, count: int, start_sec: int) -> list[str]:
    lines = []
    for i in range(count):
        ts = f"2026-08-14T10:{(start_sec + i) // 60:02d}:{(start_sec + i) % 60:02d}Z"
        req = f"req-{rng.randint(10000, 99999)}"
        lat = rng.randint(4, 92)
        node = f"node-{rng.randint(1, 16):02d}"
        lines.append(
            f"{ts} INFO  svc={service} node={node} req={req} status=200 "
            f"latency_ms={lat} pool_used={rng.randint(10, 88)}% retry=0 msg=ok"
        )
    return lines


def make_case(split: str, index: int) -> TriageCase:
    seed = _case_seed(split, index)
    rng = random.Random(seed)

    # 30% short single-chain incidents, 70% verbose 3-hop incidents that trigger compaction.
    slice_name = "short" if (index % 10) < 3 else "multi_hop"

    incident_id = f"INC-{1000 + index}"
    trace_id = f"tr-{rng.randint(100000, 999999)}"
    shard_id = f"sh-{rng.randint(100, 999)}"
    fault_code = rng.choice(FAULT_CODES)
    decoy_fault = rng.choice([c for c in FAULT_CODES if c != fault_code])
    target_worker = rng.choice(("worker_a.log", "worker_b.log"))
    other_worker = "worker_b.log" if target_worker == "worker_a.log" else "worker_a.log"
    svc = rng.choice(SERVICES)

    p1 = rng.randint(10, 60)
    p2 = rng.randint(15, 70)
    p3 = rng.randint(20, 80)

    if slice_name == "short":
        # Concise 1-2 hop incident (~120 tokens per read) that finishes without compaction.
        gateway = "\n".join(
            [
                f"2026-08-14T10:00:01Z INFO svc={svc} incident={incident_id} status=init",
                f"2026-08-14T10:00:02Z WARN svc={svc} incident={incident_id} trace={trace_id} "
                f"gateway_penalty={p1} next_log=storage.log shard={shard_id}",
                f"2026-08-14T10:00:03Z INFO svc={svc} req=req-99999 status=200 msg=ok",
            ]
        )
        storage = "\n".join(
            [
                f"2026-08-14T10:00:04Z INFO shard=sh-000 status=200 latency_ms=14 msg=ok",
                f"2026-08-14T10:00:05Z ERROR shard={shard_id} trace={trace_id} "
                f"fault_code={fault_code} storage_penalty={p2}",
            ]
        )
        logs = {
            "gateway.log": gateway,
            "storage.log": storage,
            "worker_a.log": "2026-08-14T10:00:00Z INFO msg=no_events_for_incident",
        }
        question = (
            f"Triage incident `{incident_id}`. Start with `gateway.log` to find `trace` and `shard`, "
            f"then read `storage.log` to find `fault_code`, and return "
            f'`{{"trace_id": "<tr-...>", "shard_id": "<sh-...>", "fault_code": "<ERR_...>"}}`.'
        )
    else:
        # Verbose 3-hop incident with concurrent errors across multiple incidents/traces/shards
        # (~450-550 tokens per log read) that naturally triggers context compaction after 2 reads.
        decoy_incidents = [f"INC-{2000 + (index * 7 + k) % 899}" for k in range(4)]
        decoy_traces = [f"tr-{rng.randint(100000, 999999)}" for _ in range(4)]
        decoy_shards = [f"sh-{rng.randint(100, 999)}" for _ in range(5)]
        decoy_codes = [rng.choice([c for c in FAULT_CODES if c != fault_code]) for _ in range(5)]

        gw_lines = _noise_lines(rng, "gateway", 6, 10)
        for k in range(3):
            gw_lines.insert(
                rng.randint(1, len(gw_lines) - 1),
                f"2026-08-14T10:01:{10 + k*3:02d}Z ERROR svc={rng.choice(SERVICES)} incident={decoy_incidents[k]} "
                f"trace={decoy_traces[k]} dispatched_to={other_worker if k % 2 == 0 else target_worker} "
                f"msg=upstream_dispatch_failed",
            )
        gw_lines.insert(
            rng.randint(2, len(gw_lines) - 2),
            f"2026-08-14T10:01:22Z ERROR svc={svc} incident={incident_id} trace={trace_id} "
            f"dispatched_to={target_worker} msg=upstream_dispatch_failed",
        )
        gw_lines.extend(_noise_lines(rng, "gateway", 5, 30))

        wk_lines = _noise_lines(rng, "worker", 6, 50)
        for k in range(3):
            wk_lines.insert(
                rng.randint(1, len(wk_lines) - 1),
                f"2026-08-14T10:02:{10 + k*4:02d}Z ERROR svc={rng.choice(SERVICES)} trace={decoy_traces[k]} "
                f"shard_id={decoy_shards[k]} next_log=storage.log msg=shard_write_rejected",
            )
        wk_lines.insert(
            rng.randint(2, len(wk_lines) - 2),
            f"2026-08-14T10:02:25Z ERROR svc={svc} trace={trace_id} "
            f"shard_id={shard_id} next_log=storage.log msg=shard_write_rejected",
        )
        wk_lines.extend(_noise_lines(rng, "worker", 5, 70))

        other_lines = _noise_lines(rng, "worker", 10, 50)
        for k in range(3):
            other_lines.insert(
                2 + k * 2,
                f"2026-08-14T10:02:{11 + k*5:02d}Z ERROR svc={svc} trace={decoy_traces[k]} "
                f"shard_id={decoy_shards[k]} next_log=storage.log msg=unrelated_retry",
            )

        st_lines = _noise_lines(rng, "storage", 5, 90)
        for k in range(5):
            st_lines.insert(
                rng.randint(1, len(st_lines) - 1),
                f"2026-08-14T10:03:{0 + k*3:02d}Z ERROR shard={decoy_shards[k]} fault_code={decoy_codes[k]} "
                f"msg=commit_aborted",
            )
        st_lines.insert(
            rng.randint(2, len(st_lines) - 2),
            f"2026-08-14T10:03:19Z ERROR shard={shard_id} fault_code={fault_code} "
            f"msg=commit_aborted",
        )
        st_lines.extend(_noise_lines(rng, "storage", 5, 110))

        logs = {
            "gateway.log": "\n".join(gw_lines),
            target_worker: "\n".join(wk_lines),
            other_worker: "\n".join(other_lines),
            "storage.log": "\n".join(st_lines),
        }
        question = (
            f"Triage incident `{incident_id}`. Start by reading `gateway.log` to find `trace` "
            f"and `dispatched_to` worker log; then read that worker log to find `shard_id`; "
            f"finally read `storage.log` for `shard_id` to obtain `fault_code`. Return "
            f'`{{"trace_id": "<tr-...>", "shard_id": "<sh-...>", "fault_code": "<ERR_...>"}}`.'
        )

    return TriageCase(
        case_id=f"{split}-{index:04d}",
        split=split,
        slice_name=slice_name,
        seed=seed,
        question=question,
        logs=logs,
        expected_trace_id=trace_id,
        expected_shard_id=shard_id,
        expected_fault_code=fault_code,
    )


class LogInspectorEnv:
    """In-memory log workspace for a single triage rollout."""

    def __init__(self, case: TriageCase) -> None:
        self.case = case
        self.calls = 0
        self.read_logs: list[str] = []

    def call(self, action: str, log_name: str = "", pattern: str = "") -> dict[str, Any]:
        self.calls += 1
        if action == "list_logs":
            return {"ok": True, "logs": sorted(self.case.logs.keys())}
        if action == "read_log":
            name = log_name.strip().lstrip("./")
            self.read_logs.append(name)
            if name not in self.case.logs:
                return {"ok": False, "error": f"log not found: {name}"}
            return {"ok": True, "log_name": name, "content": self.case.logs[name]}
        if action == "grep_log":
            name = log_name.strip().lstrip("./")
            self.read_logs.append(name)
            if name not in self.case.logs:
                return {"ok": False, "error": f"log not found: {name}"}
            if not pattern:
                return {"ok": False, "error": "pattern must be non-empty"}
            matches = [ln for ln in self.case.logs[name].splitlines() if pattern in ln]
            return {"ok": True, "log_name": name, "content": "\n".join(matches[:10])}
        return {"ok": False, "error": f"unsupported action: {action}"}


_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def extract_final_segment(solution_str: str) -> str:
    if not isinstance(solution_str, str):
        return ""
    if "<think>" in solution_str and "</think>" not in solution_str:
        return ""
    if "</think>" in solution_str:
        return solution_str.rsplit("</think>", 1)[-1]
    return solution_str


def grade(case: TriageCase, solution_str: str) -> dict[str, Any]:
    segment = extract_final_segment(solution_str)
    if not segment.strip():
        return {"score": 0.0, "exact": 0.0, "reason": "empty_or_unclosed_think", "slice": case.slice_name}

    for raw in reversed(_JSON_OBJ_RE.findall(segment)):
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        if "trace_id" in obj and "shard_id" in obj and "fault_code" in obj:
            trace = str(obj["trace_id"]).strip()
            shard = str(obj["shard_id"]).strip()
            code = str(obj["fault_code"]).strip()
            t_ok = trace == case.expected_trace_id
            s_ok = shard == case.expected_shard_id
            c_ok = code == case.expected_fault_code
            if t_ok and s_ok and c_ok:
                return {"score": 1.0, "exact": 1.0, "reason": "exact_match", "slice": case.slice_name}
            partial = 0.0
            if t_ok and s_ok:
                partial = 0.45
            elif t_ok or s_ok:
                partial = 0.2
            return {
                "score": partial,
                "exact": 0.0,
                "reason": (
                    f"mismatch(got={trace}:{shard}:{code},"
                    f"expected={case.expected_trace_id}:{case.expected_shard_id}:{case.expected_fault_code})"
                ),
                "slice": case.slice_name,
            }
    return {"score": 0.0, "exact": 0.0, "reason": "no_answer_json", "slice": case.slice_name}

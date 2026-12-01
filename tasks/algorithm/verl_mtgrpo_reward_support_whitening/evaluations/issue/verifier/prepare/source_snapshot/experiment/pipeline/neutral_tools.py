"""Deterministic, rollout-local numeric tools and a scalar reward adapter.

SPDX-License-Identifier: Apache-2.0
No network, filesystem, or process side effects occur in the tool environment.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Read the current integer value of one named record.",
            "parameters": {
                "type": "object",
                "properties": {"item": {"type": "string", "description": "Record name"}},
                "required": ["item"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update",
            "description": "Write an integer value to one named record. Query it first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "item": {"type": "string", "description": "Record name"},
                    "value": {"type": "integer", "description": "New absolute integer value"},
                },
                "required": ["item", "value"],
                "additionalProperties": False,
            },
        },
    },
]

CHANNEL_NAMES = ("turn_1", "turn_2", "report", "session", "zero_weight")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@dataclass
class NeutralState:
    """A fresh copy is constructed per rollout, including repeated group samples."""

    scenario: dict[str, Any]
    values: dict[str, int] = field(init=False)
    events: list[dict[str, Any]] = field(default_factory=list)
    looked_up_target: bool = False

    def __post_init__(self) -> None:
        self.values = {str(k): int(v) for k, v in self.scenario["initial_state"].items()}
        self.target_item = str(self.scenario["target_item"])
        self.expected_value = (
            int(self.scenario["initial_state"][self.target_item]) + int(self.scenario["delta"])
        ) * int(self.scenario.get("multiplier", 1))

    def execute(self, name: str, arguments: Any) -> dict[str, Any]:
        """Execute actual tool semantics; incorrect actions can receive valid zero."""
        before = dict(self.values)
        correct = False
        result: dict[str, Any]
        if not isinstance(arguments, dict):
            result = {"error": "arguments must be a JSON object"}
        elif name not in ("lookup", "update"):
            result = {"error": "unknown tool", "name": name}
        elif arguments.get("item") not in self.values:
            result = {"error": "unknown record", "item": arguments.get("item")}
        elif name == "lookup":
            item = arguments["item"]
            result = {"item": item, "value": self.values[item]}
            correct = item == self.target_item and set(arguments) == {"item"}
            if correct:
                self.looked_up_target = True
        elif not isinstance(arguments.get("value"), int) or isinstance(arguments.get("value"), bool):
            result = {"error": "value must be an integer"}
        else:
            item = arguments["item"]
            self.values[item] = arguments["value"]
            result = {"item": item, "value": self.values[item], "updated": True}
            correct = (
                item == self.target_item
                and arguments["value"] == self.expected_value
                and self.looked_up_target
                and set(arguments) == {"item", "value"}
            )
        event = {
            "name": name,
            "arguments": arguments,
            "result": result,
            "before": before,
            "after": dict(self.values),
            "correct": bool(correct),
            "executed": "error" not in result,
        }
        self.events.append(event)
        return event


def parse_final_report(text: str) -> dict[str, Any] | None:
    """Only evaluate an explicit report, never numbers appearing in observations."""
    matches = re.findall(r"<final>\s*(\{.*?\})\s*</final>", text, re.DOTALL)
    if not matches:
        return None
    try:
        value = json.loads(matches[-1])
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def evaluate_trajectory(
    scenario: dict[str, Any], events: list[dict[str, Any]], final_text: str, final_state: dict[str, int]
) -> dict[str, bool]:
    """Evaluate tool facts and the last generated report independently of reward."""
    item = str(scenario["target_item"])
    expected = (int(scenario["initial_state"][item]) + int(scenario["delta"])) * int(scenario.get("multiplier", 1))
    report = parse_final_report(final_text)
    # Replay public tool semantics without consuming the training producer's
    # `correct` flag or its channel scores. The observed state must agree too.
    replayed = {str(k): int(v) for k, v in scenario["initial_state"].items()}
    queried = False
    updated = False
    for event in events:
        arguments = event.get("arguments")
        if not isinstance(arguments, dict) or arguments.get("item") not in replayed:
            continue
        target = arguments["item"]
        if event["name"] == "lookup":
            result = event.get("result", {})
            if (target == item and set(arguments) == {"item"}
                    and result.get("item") == item and result.get("value") == replayed[item]):
                queried = True
        elif event["name"] == "update":
            value = arguments.get("value")
            if not isinstance(value, int) or isinstance(value, bool):
                continue
            replayed[target] = value
            if target == item and value == expected and queried and set(arguments) == {"item", "value"}:
                updated = True
    state_correct = final_state == replayed and final_state.get(item) == expected
    report_correct = bool(
        report is not None
        and report.get("item") == item
        and isinstance(report.get("value"), int)
        and not isinstance(report.get("value"), bool)
        and report["value"] == expected
    )
    return {
        "queried_target": queried,
        "updated_target": updated,
        "state_correct": state_correct,
        "report_correct": report_correct,
        "success": queried and updated and state_correct and report_correct,
    }


def action_score(events: list[dict[str, Any]], generated_tokens: int, expected_tool: str) -> float:
    """Correct actions get concise-call credit; malformed/wrong actions get valid 0.

    The small, bounded token cost gives genuine generated call variants graded
    efficiency credit. Its coefficient is fixed and shared across both arms.
    """
    correct = len(events) == 1 and events[0]["name"] == expected_tool and events[0]["correct"]
    return (1.0 - min(0.5, 0.002 * int(generated_tokens))) if correct else 0.0


def build_credit(
    sample_id: str,
    case_kind: str,
    scenario: dict[str, Any],
    spans: list[list[int]],
    turn_events: list[list[dict[str, Any]]],
    final_text: str,
    state: NeutralState,
    truncated: bool,
) -> dict[str, Any]:
    """Eligibility follows a preregistered turn schedule, never reward/advantage."""
    evaluation = evaluate_trajectory(scenario, state.events, final_text, state.values)
    first = spans[:1]
    second = spans[1:2]
    report = spans[2:3]
    first_score = action_score(turn_events[0], first[0][1] - first[0][0], "lookup") if first else 0.0
    second_score = (
        action_score(turn_events[1], second[0][1] - second[0][0], "update") if second else 0.0
    )
    channels = [
        {"name": "turn_1", "value": first_score, "valid": bool(first), "weight": 1.0, "spans": first},
        {
            "name": "turn_2",
            "value": second_score,
            "valid": bool(second),
            "weight": 0.0 if case_kind == "turn2_zero_weight" else 1.0,
            "spans": second,
        },
        {"name": "report", "value": float(evaluation["report_correct"]), "valid": False,
         "weight": 1.0, "spans": report},
        {"name": "session", "value": float(evaluation["success"]), "valid": case_kind == "session_full",
         "weight": 1.0, "spans": spans},
        {"name": "zero_weight", "value": float(evaluation["report_correct"]), "valid": bool(report),
         "weight": 0.0, "spans": report},
    ]
    return {
        "schema_version": 1,
        "sample_id": sample_id,
        "case_kind": case_kind,
        "channels": channels,
        "turn_spans": spans,
        "tool_records": turn_events,
        "final_state": dict(state.values),
        "final_text": final_text,
        "evaluation": evaluation,
        "heldout_success": bool(evaluation["success"]),
        "truncated": bool(truncated),
        "efficiency_token_cost": 0.002,
    }


def compute_score(
    data_source: str, solution_str: str, ground_truth: str, extra_info: dict[str, Any] | None = None, **kwargs: Any
) -> dict[str, float]:
    """veRL async naive reward API: ragged evidence stays outside scalar metrics."""
    del solution_str, ground_truth, kwargs
    if data_source != "neutral_state_v1":
        raise ValueError(f"Unsupported neutral data source: {data_source}")
    credit = (extra_info or {}).get("neutral_credit")
    if not isinstance(credit, dict):
        raise ValueError("neutral_credit metadata missing from actual agent rollout")
    channels = {c["name"]: c for c in credit["channels"]}
    if set(channels) != set(CHANNEL_NAMES):
        raise ValueError("Unexpected neutral channel schema")
    score = sum(float(c["value"]) * float(c["weight"]) for c in channels.values() if c["valid"])
    result = {"score": score, "acc": float(credit["heldout_success"]),
              "num_assistant_turns": float(len(credit["turn_spans"])), "truncated": float(credit["truncated"])}
    for name in CHANNEL_NAMES:
        channel = channels[name]
        result[f"{name}_value"] = float(channel["value"])
        result[f"{name}_valid"] = float(channel["valid"])
        result[f"{name}_weight"] = float(channel["weight"])
    return result

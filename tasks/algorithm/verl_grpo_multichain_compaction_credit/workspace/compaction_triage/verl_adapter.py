"""veRL BaseTool and deterministic grader for the multi-turn incident log-triage task."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

from compaction_triage.workload import LogInspectorEnv, TriageCase, grade, make_case


def case_from_id(case_id: str) -> TriageCase:
    split, index = case_id.rsplit("-", 1)
    return make_case(split, int(index))


class LogInspectorTool(BaseTool):
    def __init__(self, config: dict[str, Any], tool_schema: OpenAIFunctionToolSchema) -> None:
        self.instances: dict[str, LogInspectorEnv] = {}
        super().__init__(config, tool_schema)

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return OpenAIFunctionToolSchema.model_validate(
            {
                "type": "function",
                "function": {
                    "name": "log_inspector",
                    "description": "List or read service log files for the current incident.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": ["list_logs", "read_log", "grep_log"],
                            },
                            "log_name": {
                                "type": "string",
                                "description": "Log filename for read_log or grep_log (e.g. gateway.log).",
                            },
                            "pattern": {
                                "type": "string",
                                "description": "Substring filter for grep_log.",
                            },
                        },
                        "required": ["action"],
                        "additionalProperties": False,
                    },
                },
            }
        )

    async def create(
        self,
        instance_id: str | None = None,
        case_id: str | None = None,
        **kwargs: Any,
    ) -> tuple[str, ToolResponse]:
        case_id = case_id or kwargs.get("create_kwargs", {}).get("case_id")
        instance_id = instance_id or str(uuid4())
        self.instances[instance_id] = LogInspectorEnv(case_from_id(case_id))
        return instance_id, ToolResponse()

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs: Any,
    ) -> tuple[ToolResponse, float, dict[str, Any]]:
        env = self.instances[instance_id]
        result = env.call(
            action=str(parameters.get("action", "")),
            log_name=str(parameters.get("log_name", "")),
            pattern=str(parameters.get("pattern", "")),
        )
        run_dir = os.environ.get("TRIAGE_RUN_DIR")
        if run_dir:
            trace_dir = Path(run_dir) / "tool_traces"
            trace_dir.mkdir(parents=True, exist_ok=True)
            with (trace_dir / f"{instance_id}.jsonl").open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "case_id": env.case.case_id,
                            "call": env.calls,
                            "parameters": parameters,
                            "ok": result.get("ok", False),
                        }
                    )
                    + "\n"
                )
        if result.get("ok") and str(parameters.get("action", "")) in ("read_log", "grep_log"):
            text = f"LOG: {result['log_name']}\n{result['content']}"
        else:
            text = json.dumps(result, ensure_ascii=False)
        return ToolResponse(text=text), 0.0, {"calls": env.calls}

    async def release(self, instance_id: str, **kwargs: Any) -> None:
        self.instances.pop(instance_id, None)


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    result = grade(case_from_id(ground_truth), solution_str)
    return {"score": float(result["score"]), "acc": float(result["exact"])}

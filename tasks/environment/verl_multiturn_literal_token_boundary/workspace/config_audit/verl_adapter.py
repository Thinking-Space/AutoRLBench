"""veRL BaseTool and deterministic grader for the service/template config audit task."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

from config_audit.workload import AuditCase, WorkspaceEnv, grade, make_case


def case_from_id(case_id: str) -> AuditCase:
    split, index = case_id.rsplit("-", 1)
    return make_case(split, int(index))


class WorkspaceAuditTool(BaseTool):
    def __init__(self, config: dict[str, Any], tool_schema: OpenAIFunctionToolSchema) -> None:
        self.instances: dict[str, WorkspaceEnv] = {}
        super().__init__(config, tool_schema)

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return OpenAIFunctionToolSchema.model_validate(
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file from the repository workspace by relative path.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Relative file path to read (e.g. profiles/service_alpha.yaml).",
                            },
                        },
                        "required": ["path"],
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
        self.instances[instance_id] = WorkspaceEnv(case_from_id(case_id))
        return instance_id, ToolResponse()

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs: Any,
    ) -> tuple[ToolResponse, float, dict[str, Any]]:
        env = self.instances[instance_id]
        result = env.call(
            action="read_file",
            path=str(parameters.get("path", "")),
        )
        run_dir = os.environ.get("AUDIT_RUN_DIR")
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
        if result.get("ok"):
            text = f"FILE: {result['path']}\n{result['content']}"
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
    return {"score": float(result["score"]), "acc": float(result["score"])}

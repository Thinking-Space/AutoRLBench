"""A small veRL loop using actual model generations and rollout-local tools.

SPDX-License-Identifier: Apache-2.0
Uses the public veRL AgentLoopBase and Hermes parser APIs; no internal framework.
"""

from __future__ import annotations

import asyncio
import copy
import json
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.experimental.agent_loop.tool_parser import ToolParser
from verl.utils.profiler import simple_timer

from neutral_tools import TOOL_SCHEMAS, NeutralState, build_credit, canonical_json


@register("neutral_tool")
class NeutralToolAgentLoop(AgentLoopBase):
    @classmethod
    def init_class(cls, config, tokenizer, processor, **kwargs):
        del kwargs
        if cls._class_initialized:
            return
        cls._class_initialized = True
        cls.tokenizer = tokenizer
        cls.processor = processor
        cls.response_length = int(config.actor_rollout_ref.rollout.response_length)
        cls.max_assistant_turns = 3
        cls.tool_parser = ToolParser.get_tool_parser("hermes", tokenizer)
        cls.template_kwargs = dict(config.data.get("apply_chat_template_kwargs", {}))
        cls.template_kwargs["enable_thinking"] = False

    async def _template(self, messages: list[dict[str, Any]], *, tools: bool) -> list[int]:
        kwargs = {"add_generation_prompt": True, "tokenize": True, **self.template_kwargs}
        if tools:
            kwargs["tools"] = TOOL_SCHEMAS
        return await self.loop.run_in_executor(None, lambda: self.tokenizer.apply_chat_template(messages, **kwargs))

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        if kwargs.get("multi_modal_data"):
            raise ValueError("This neutral numeric task is text-only")
        extra_info = copy.deepcopy(kwargs["extra_info"])
        scenario = extra_info["scenario"]
        state = NeutralState(scenario)
        messages = [dict(message) for message in kwargs["raw_prompt"]]
        prompt_ids = await self._template(messages, tools=True)
        response_ids: list[int] = []
        response_mask: list[int] = []
        response_logprobs: list[float] = []
        spans: list[list[int]] = []
        turn_events: list[list[dict[str, Any]]] = []
        metrics: dict[str, float] = {}
        assistant_texts: list[str] = []
        request_id = uuid4().hex
        truncated = False
        tool_observation_count = 0
        logprobs_available = True

        for turn_index in range(self.max_assistant_turns):
            remaining = self.response_length - len(response_ids)
            if remaining <= 0:
                truncated = True
                break
            turn_sampling = dict(sampling_params)
            turn_sampling["max_tokens"] = min(256, remaining)
            with simple_timer("generate_sequences", metrics):
                generated = await self.server_manager.generate(
                    request_id=request_id, prompt_ids=prompt_ids + response_ids, sampling_params=turn_sampling
                )
            tokens = list(generated.token_ids)
            if not tokens:
                raise ValueError("Actual model generation returned zero tokens")
            if len(tokens) > remaining:
                tokens = tokens[:remaining]
                truncated = True
            if len(tokens) >= turn_sampling["max_tokens"] and tokens[-1] != self.tokenizer.eos_token_id:
                truncated = True
            start = len(response_ids)
            response_ids.extend(tokens)
            response_mask.extend([1] * len(tokens))
            spans.append([start, len(response_ids)])
            if generated.log_probs is None:
                logprobs_available = False
            else:
                response_logprobs.extend(list(generated.log_probs)[:len(tokens)])
            text = await self.loop.run_in_executor(
                None, lambda token_ids=tokens: self.tokenizer.decode(token_ids, skip_special_tokens=False)
            )
            assistant_texts.append(text)
            try:
                _, calls = await self.tool_parser.extract_tool_calls(tokens)
            except (TypeError, ValueError, KeyError):
                calls = []
            events: list[dict[str, Any]] = []
            observations = []
            with simple_timer("tool_calls", metrics):
                # A valid protocol has one call per assistant turn. Extra calls are
                # recorded as an invalid action, not silently rewarded as correct.
                for call in calls:
                    try:
                        arguments = json.loads(call.arguments) if isinstance(call.arguments, str) else call.arguments
                    except (TypeError, ValueError):
                        arguments = None
                    event = state.execute(call.name, arguments)
                    events.append(event)
                    observations.append({"role": "tool", "content": canonical_json(event["result"])})
            turn_events.append(events)
            if len(response_ids) >= self.response_length:
                truncated = True
                break
            if not observations or turn_index == self.max_assistant_turns - 1:
                break

            # Qwen's template can encode a standalone tool-response suffix. It has
            # no system prompt for a tool-only message. Do not retokenize generated
            # assistant output; its token coordinates and logprobs remain intact.
            observation_ids = await self._template(observations, tools=False)
            if len(response_ids) + len(observation_ids) >= self.response_length:
                truncated = True
                break
            response_ids.extend(observation_ids)
            response_mask.extend([0] * len(observation_ids))
            if logprobs_available:
                response_logprobs.extend([0.0] * len(observation_ids))
            tool_observation_count += len(observations)

        if not spans:
            raise ValueError("No real assistant span was generated")
        final_text = assistant_texts[-1]
        credit = build_credit(
            str(extra_info["sample_id"]), str(extra_info["case_kind"]), scenario,
            spans, turn_events, final_text, state, truncated,
        )
        if logprobs_available and len(response_logprobs) != len(response_ids):
            raise ValueError("Generated logprob/response coordinate mismatch")
        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=response_logprobs if logprobs_available else None,
            multi_modal_data={},
            num_turns=1 + len(spans) + tool_observation_count,
            metrics=metrics,
            extra_fields={"neutral_credit": credit},
        )

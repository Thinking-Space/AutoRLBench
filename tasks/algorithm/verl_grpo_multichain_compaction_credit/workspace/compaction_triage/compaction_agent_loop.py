"""Multi-chain context-compaction ToolAgentLoop for veRL."""

from __future__ import annotations

import logging
import os
from typing import Any, Optional
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopOutput,
    ToolListWrap,
    register,
)
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op
from verl.workers.rollout.replica import TokenOutput

from compaction_triage.workload import COMPACTION_PROMPT

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

CONTINUATION_USER_PROMPT = (
    "Continue investigating the incident from the verified handoff summary above. "
    "Use `log_inspector` for any remaining log files, then output the final JSON answer."
)


@register("compaction_tool_agent")
class CompactionToolAgentLoop(ToolAgentLoop):
    """ToolAgentLoop that compacts long tool histories into continuation chains."""

    def __init__(self, *args: Any, tools: Optional[ToolListWrap] = None, **kwargs: Any) -> None:
        super().__init__(*args, tools=tools, **kwargs)
        self.compact_trigger_tokens = int(os.environ.get("COMPACT_TRIGGER_TOKENS", "1050"))
        self.max_chains = int(os.environ.get("COMPACT_MAX_CHAINS", "4"))

    def _finalize_chain(
        self,
        agent_data: AgentData,
        *,
        session_id: str,
        chain_index: int,
        is_terminal: bool,
        compacted: bool,
    ) -> AgentLoopOutput:
        resp_len = len(agent_data.response_mask)
        response_ids = agent_data.prompt_ids[-resp_len:] if resp_len > 0 else []
        prompt_ids = agent_data.prompt_ids[: len(agent_data.prompt_ids) - resp_len]
        extra = dict(agent_data.extra_fields)
        extra.update(
            {
                "turn_scores": list(agent_data.turn_scores),
                "tool_rewards": list(agent_data.tool_rewards),
                "session_id": session_id,
                "chain_index": chain_index,
                "is_terminal_chain": is_terminal,
                "compacted": compacted,
            }
        )
        return AgentLoopOutput(
            prompt_ids=prompt_ids[: self.prompt_length],
            response_ids=response_ids[: self.response_length],
            response_mask=agent_data.response_mask[: self.response_length],
            multi_modal_data={},
            mm_processor_kwargs=agent_data.mm_processor_kwargs,
            response_logprobs=(
                agent_data.response_logprobs[: self.response_length]
                if agent_data.response_logprobs
                else None
            ),
            num_turns=agent_data.user_turns + agent_data.assistant_turns + 1,
            metrics=dict(agent_data.metrics),
            extra_fields=extra,
        )

    async def _run_compaction_summary(
        self,
        agent_data: AgentData,
        sampling_params: dict[str, Any],
    ) -> list[int]:
        """Ask the policy to produce a compact handoff summary closing the current chain."""
        compact_msg = [{"role": "user", "content": COMPACTION_PROMPT}]
        compact_prompt_ids = await self.apply_chat_template(
            compact_msg,
            remove_system_prompt=True,
        )
        compact_prompt_ids = self.turn_separator + compact_prompt_ids
        agent_data.prompt_ids += compact_prompt_ids
        agent_data.response_mask += [0] * len(compact_prompt_ids)
        if agent_data.response_logprobs:
            agent_data.response_logprobs += [0.0] * len(compact_prompt_ids)
        agent_data.user_turns += 1

        summary_params = {**sampling_params, "max_tokens": 256}
        with simple_timer("generate_sequences", agent_data.metrics):
            summary_out: TokenOutput = await self.server_manager.generate(
                request_id=f"{agent_data.request_id}-compact",
                prompt_ids=agent_data.prompt_ids,
                sampling_params=summary_params,
                image_data=None,
                video_data=None,
                audio_data=None,
                mm_processor_kwargs={},
            )
        summary_ids = list(summary_out.token_ids)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_id is not None and (not summary_ids or summary_ids[-1] != eos_id):
            summary_ids.append(int(eos_id))
            if summary_out.log_probs:
                summary_logprobs = list(summary_out.log_probs) + [0.0]
            else:
                summary_logprobs = None
        else:
            summary_logprobs = list(summary_out.log_probs) if summary_out.log_probs else None
        agent_data.assistant_turns += 1
        agent_data.prompt_ids += summary_ids
        agent_data.response_mask += [1] * len(summary_ids)
        if summary_logprobs is not None:
            agent_data.response_logprobs += summary_logprobs
        elif agent_data.response_logprobs:
            agent_data.response_logprobs += [0.0] * len(summary_ids)
        return summary_ids

    async def _build_continuation_agent_data(
        self,
        base_messages: list[dict[str, Any]],
        summary_ids: list[int],
        *,
        active_tools: dict[str, Any],
        active_tool_schemas: list[dict[str, Any]],
        tools_kwargs: dict[str, Any],
        session_id: str,
        chain_index: int,
    ) -> AgentData:
        """Initialize the next chain carrying the previous chain's summary forward."""
        next_data = AgentData(
            messages=list(base_messages),
            image_data=None,
            video_data=None,
            audio_data=None,
            mm_processor_kwargs={},
            metrics={},
            request_id=f"{session_id}-c{chain_index}",
            tools_kwargs=tools_kwargs,
        )
        next_data._active_tools = active_tools
        next_data._active_tool_schemas = active_tool_schemas

        base_prompt_ids = await self.apply_chat_template(
            base_messages,
            tools=active_tool_schemas,
        )
        continue_ids = await self.apply_chat_template(
            [{"role": "user", "content": CONTINUATION_USER_PROMPT}],
            remove_system_prompt=True,
        )
        continue_ids = self.turn_separator + continue_ids

        # Carry over the handoff summary from the previous chain as the opening
        # assistant turn before the continuation user instruction.
        next_data.prompt_ids = list(base_prompt_ids) + list(summary_ids) + list(continue_ids)
        next_data.response_mask = [1] * len(summary_ids) + [0] * len(continue_ids)
        next_data.response_logprobs = [0.0] * (len(summary_ids) + len(continue_ids))
        next_data.user_turns = 1
        return next_data

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs: Any) -> list[AgentLoopOutput]:
        base_messages = list(kwargs["raw_prompt"])
        session_id = uuid4().hex
        tools_kwargs = kwargs.get("tools_kwargs", {})
        extra_info = kwargs.get("extra_info", {}) or {}
        tool_selection = extra_info.get("tool_selection")
        if tool_selection and self.tools:
            active_tools = {name: self.tools[name] for name in tool_selection if name in self.tools}
            active_tool_schemas = [
                t.tool_schema.model_dump(exclude_unset=True, exclude_none=True)
                for t in active_tools.values()
            ]
        else:
            active_tools = self.tools
            active_tool_schemas = self.tool_schemas

        chains: list[AgentLoopOutput] = []
        chain_index = 0
        agent_data = AgentData(
            messages=list(base_messages),
            image_data=None,
            video_data=None,
            audio_data=None,
            mm_processor_kwargs={},
            metrics={},
            request_id=f"{session_id}-c0",
            tools_kwargs=tools_kwargs,
        )
        agent_data._active_tools = active_tools
        agent_data._active_tool_schemas = active_tool_schemas

        state = AgentState.PENDING
        while True:
            if state == AgentState.PENDING:
                state = await self._handle_pending_state(agent_data, sampling_params)
            elif state == AgentState.GENERATING:
                state = await self._handle_generating_state(agent_data, sampling_params)
            elif state == AgentState.PROCESSING_TOOLS:
                state = await self._handle_processing_tools_state(agent_data)
                if (
                    state == AgentState.GENERATING
                    and chain_index + 1 < self.max_chains
                    and len(agent_data.prompt_ids) >= self.compact_trigger_tokens
                ):
                    summary_ids = await self._run_compaction_summary(agent_data, sampling_params)
                    chains.append(
                        self._finalize_chain(
                            agent_data,
                            session_id=session_id,
                            chain_index=chain_index,
                            is_terminal=False,
                            compacted=True,
                        )
                    )
                    chain_index += 1
                    agent_data = await self._build_continuation_agent_data(
                        base_messages,
                        summary_ids,
                        active_tools=active_tools,
                        active_tool_schemas=active_tool_schemas,
                        tools_kwargs=tools_kwargs,
                        session_id=session_id,
                        chain_index=chain_index,
                    )
                    state = AgentState.GENERATING
            else:
                chains.append(
                    self._finalize_chain(
                        agent_data,
                        session_id=session_id,
                        chain_index=chain_index,
                        is_terminal=True,
                        compacted=False,
                    )
                )
                break

        num_chains = len(chains)
        for ch in chains:
            ch.extra_fields["num_chains"] = num_chains
        return chains

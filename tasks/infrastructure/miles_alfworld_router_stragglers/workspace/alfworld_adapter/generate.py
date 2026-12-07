"""Full-history TITO rollout with a single packed sample per episode."""
import asyncio
import logging
import sys
import time
from copy import deepcopy

import httpx

from alfworld_adapter.protocol import project, task_from_observation
from alfworld_adapter.tito import EpisodePacker, initial_ids, next_ids
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_utils.generate_endpoint_utils import (
    compute_request_payload, compute_routing_headers, update_sample_from_response,
)
from miles.utils.http_utils import post
from miles.utils.types import Sample


class EnvironmentRPCError(RuntimeError):
    pass


class TransientGenerationError(RuntimeError):
    pass


async def rpc(client, path, data, **kwargs):
    response = await client.post(path, json=data, **kwargs)
    if response.is_error:
        raise EnvironmentRPCError(f'ALFWorld RPC {path} failed ({response.status_code}): {response.text}; request={data}')
    try:
        return response.json()
    except ValueError as exc:
        raise EnvironmentRPCError(f"Invalid ALFWorld RPC JSON: {path}") from exc


async def close_session(client, token):
    # Close is idempotent. Retry a failed episode, not an ambiguous step.
    for attempt in range(3):
        try:
            await rpc(client, f"/sessions/{token}/close", {}, timeout=10)
            return
        except (EnvironmentRPCError, httpx.TransportError):
            if attempt == 2:
                raise
            await asyncio.sleep(attempt + 1)


def cancelled_sample(parent):
    sample = deepcopy(parent)
    sample.status = Sample.Status.ABORTED
    sample.reward = None
    return GenerateFnOutput(samples=sample)


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    args, state, parent = input.args, input.state, input.sample
    if args.partial_rollout:
        raise ValueError("ALFWorld does not support partial rollout")
    if not hasattr(state, "_alfworld_gate"):
        state._alfworld_gate = asyncio.Semaphore(args.alfworld_env_concurrency)
    start = time.monotonic()
    async with state._alfworld_gate:
        if state.aborted:
            return cancelled_sample(parent)
        retries = getattr(args, "alfworld_episode_retries", 4)
        for attempt in range(retries + 1):
            if state.aborted:
                return cancelled_sample(parent)
            try:
                output = await episode(input)
                finish = time.monotonic()
                output.samples.metadata.update(episode_started=start, episode_finished=finish, episode_seconds=finish-start)
                return output
            except (EnvironmentRPCError, httpx.TransportError, TransientGenerationError):
                if state.aborted:
                    return cancelled_sample(parent)
                if attempt == retries:
                    raise
                logging.getLogger(__name__).warning(
                    "Retry ALFWorld episode same game=%s index=%s attempt=%s",
                    parent.metadata["alfworld_game"], parent.index, attempt + 1, exc_info=True)
                await asyncio.sleep(min(2 ** attempt, 8))


async def episode(input):
    args, state, parent = input.args, input.state, input.sample
    metadata = parent.metadata or {}
    game, split = metadata["alfworld_game"], metadata["alfworld_split"]
    rid = parent.rollout_id if parent.rollout_id is not None else parent.index
    if rid is None:
        raise ValueError("ALFWorld requires stable rollout identity")
    spans = []
    packer = EpisodePacker()
    previous_tokens = None
    context_truncated = False
    context_limit = args.eval_max_context_len if input.evaluation else args.rollout_max_context_len
    async with httpx.AsyncClient(base_url=args.alfworld_service_url, timeout=180, trust_env=False) as client:
        env = await rpc(client, "/sessions", {"game": game, "split": split})
        token = env["session_id"]
        try:
            task = task_from_observation(env["observation"])
            for turn in range(50):
                if state.aborted:
                    return cancelled_sample(parent)
                obs, commands = env["observation"], env["commands"]
                if previous_tokens is None:
                    ids = initial_ids(state.tokenizer, obs, commands, task, [])
                    if len(ids) > args.rollout_max_prompt_len:
                        raise ValueError(f"ALFWorld initial prompt exceeds budget: {game}")
                else:
                    ids = next_ids(state.tokenizer, previous_tokens, obs, commands, task, turn + 1)
                    if ids[:len(previous_tokens)] != previous_tokens:
                        raise RuntimeError("ALFWorld lost sampled token prefix")
                if len(ids) >= context_limit:
                    if previous_tokens is None:
                        raise ValueError("ALFWorld initial prompt leaves no generation budget")
                    context_truncated = True
                    break
                sample = deepcopy(parent)
                sample.rollout_id = rid
                sample.prompt = state.tokenizer.decode(ids, skip_special_tokens=False)
                sample.tokens = list(ids)
                sample.response = ""
                sample.response_length = 0
                sample.loss_mask = []
                sample.rollout_log_probs = []
                sample.reward = None
                sample.status = Sample.Status.PENDING
                params = {**input.sampling_params,
                          "max_new_tokens": min(args.alfworld_turn_max_tokens, context_limit - len(ids))}
                payload, _ = compute_request_payload(args, sample.tokens, params)
                if payload is None:
                    raise RuntimeError("ALFWorld generation has no context budget")
                try:
                    response = await post(
                        f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate",
                        payload, headers=compute_routing_headers(args, sample))
                except Exception:
                    if state.aborted:
                        return cancelled_sample(parent)
                    raise
                if state.aborted:
                    return cancelled_sample(parent)
                await update_sample_from_response(args, sample, payload, response, update_loss_mask=True)
                if state.aborted:
                    return cancelled_sample(parent)
                if not sample.response_length or sample.status == Sample.Status.ABORTED:
                    raise TransientGenerationError("ALFWorld received an unexpected empty or aborted generation")
                action, format_valid = project(sample.response, commands)
                env = await rpc(client, f"/sessions/{token}/step", {"action": action})
                if state.aborted:
                    return cancelled_sample(parent)
                spans.append({"turn": turn + 1, "observation": obs, "action": action,
                              "format_valid": format_valid, "admissible": action in commands,
                              "response": sample.response, "actor_tokens": sample.response_length,
                              "prompt_tokens": len(ids), "next_observation": env["observation"]})
                sample.metadata = {
                    **metadata, "alfworld_turn": turn + 1,
                    "ppo_turns": [{"turn_number": turn + 1, "response_offset": 0,
                                   "action_length": sample.response_length}],
                }
                if sample.tokens[:len(ids)] != ids or len(sample.tokens) > context_limit:
                    raise RuntimeError("ALFWorld generation token/context mismatch")
                packer.add(sample, turn + 1)
                previous_tokens = list(sample.tokens)
                if env["done"] or env["success"]:
                    break
            if state.aborted:
                return cancelled_sample(parent)
            samples = packer.finish(state.tokenizer)
            reward = float(env["success"])
            for sample in samples:
                sample.reward = reward
                sample.status = Sample.Status.COMPLETED if env["done"] or env["success"] else Sample.Status.TRUNCATED
                sample.metadata.update({"alfworld_success": bool(reward), "alfworld_turns": len(spans),
                                        "alfworld_context_truncated": context_truncated,
                                        "alfworld_masked_context_tokens": packer.masked_context_tokens,
                                        "alfworld_invalid_format": sum(not s["format_valid"] for s in spans),
                                        "alfworld_invalid_action": sum(not s["admissible"] for s in spans)})
                sample.validate()
            # One training row and one archive per episode.
            samples[-1].metadata["alfworld_trajectory"] = spans
            return GenerateFnOutput(samples=samples[0])
        finally:
            original_error = sys.exc_info()[0]
            try:
                await close_session(client, token)
            except (EnvironmentRPCError, httpx.TransportError):
                if not state.aborted and original_error is None:
                    raise
                logging.getLogger(__name__).warning(
                    "ALFWorld session cleanup failed token=%s", token, exc_info=True)

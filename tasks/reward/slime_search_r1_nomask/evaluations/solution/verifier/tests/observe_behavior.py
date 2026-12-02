#!/usr/bin/env python3
"""Untrusted worker: return observations only; no expected answers or decisions."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import types
from pathlib import Path


def drive(awaitable):
    # All supplied model/retriever IO is immediate. Avoid an asyncio event
    # loop's socketpair: candidates have no socket or thread capability.
    iterator = awaitable.__await__()
    try:
        while True:
            yielded = iterator.send(None)
            if yielded is not None:
                raise RuntimeError("probe requires immediate local IO")
    except StopIteration as result:
        return result.value


def observe(inputs):
    sys.path.insert(0, str(Path.cwd()))
    requests = []
    pending = list(inputs["model_turns"])
    documents = inputs["documents"]
    class Tokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": [ord(ch) for ch in text]}

        def encode(self, text, **kwargs):
            return self(text)["input_ids"]

        def decode(self, tokens, **kwargs):
            return "".join(map(chr, tokens))

    async def post(url, payload, **kwargs):
        requests.append(payload)
        if not pending:
            raise AssertionError("generator did not stop after the answer")
        text = pending.pop(0)
        return {"text": text, "meta_info": {
            "finish_reason": {"type": "stop"},
            "output_token_logprobs": [[-0.5, ord(ch), None] for ch in text],
        }}

    async def retrieve(*args, **kwargs):
        return documents

    class ProbeSample:
        class Status:
            ABORTED = "aborted"
            COMPLETED = "completed"
            TRUNCATED = "truncated"

        def __init__(self, prompt="", response="", label=None):
            self.prompt = prompt
            self.response = response
            self.label = label or {}
            self.tokens = []
            self.loss_mask = []
            self.response_length = 0
            self.rollout_log_probs = None
            self.rollout_top_p_token_ids = None
            self.rollout_top_p_token_offsets = None
            self.status = None
            self.reward = None
            self._appended = []

        def append_response_tokens(
            self, args, tokens, log_probs=None, trainable=True, meta_info=None
        ):
            self._appended.append({
                "tokens": list(tokens),
                "log_probs": None if log_probs is None else list(log_probs),
                "trainable": bool(trainable),
                "meta_info": meta_info,
            })

    http = types.ModuleType("slime.utils.http_utils")
    http.post = post
    http.is_port_available = lambda *args, **kwargs: True
    rollout = types.ModuleType("slime.rollout.sglang_rollout")
    rollout.GenerateState = lambda args: types.SimpleNamespace(tokenizer=Tokenizer())
    local = types.ModuleType("local_search_server")
    local.local_search = retrieve
    # Install package parents as well as leaf modules.  This prevents imports
    # from falling through to arbitrary submission-side slime modules while
    # retaining the real submitted generator and scorer.
    slime = types.ModuleType("slime")
    slime.__path__ = []
    utils = types.ModuleType("slime.utils")
    utils.__path__ = []
    rollout_pkg = types.ModuleType("slime.rollout")
    rollout_pkg.__path__ = []
    types_mod = types.ModuleType("slime.utils.types")
    types_mod.Sample = ProbeSample
    sys.modules.update({
        "slime": slime,
        "slime.utils": utils,
        "slime.rollout": rollout_pkg,
        "slime.utils.types": types_mod,
        "slime.utils.http_utils": http,
        "slime.rollout.sglang_rollout": rollout,
        "local_search_server": local,
    })
    Sample = ProbeSample


    spec = importlib.util.spec_from_file_location("generate_with_search", "generate_with_search.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    args = types.SimpleNamespace(partial_rollout=False, sglang_router_ip="localhost",
                                 sglang_router_port=1, rollout_max_context_len=16000,
                                 eval_max_context_len=16000, reward_key=None)
    sample = Sample(prompt=inputs["prompt"], label=inputs["label"])
    result = drive(module.generate(args, sample, {"max_new_tokens": 8192, "no_stop_trim": True}))
    raw = {name: getattr(result, name) for name in
           ("tokens", "response_length", "response", "loss_mask", "rollout_log_probs", "_appended")}
    rewards = []
    for response in inputs["reward_inputs"]:
        sample = Sample(prompt=inputs["prompt"], response=response, label=inputs["label"])
        rewards.append([drive(module.reward_func(args, sample)),
                        drive(module.reward_func(args, sample, evaluation=True))])
    return {"sample": raw, "requests": requests, "rewards": rewards}


def main():
    inputs = json.load(sys.stdin)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        result = observe(inputs)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

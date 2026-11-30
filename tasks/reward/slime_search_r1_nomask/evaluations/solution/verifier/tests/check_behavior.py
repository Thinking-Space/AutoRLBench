#!/usr/bin/env python3
"""Trusted Search-R1 contract checks over isolated candidate observations."""
from __future__ import annotations

import importlib.util
import json
import math
import resource
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_OUTPUT_BYTES = 2 << 20


def _sandbox():
    path = Path("/tests/graded_code.py")
    spec = importlib.util.spec_from_file_location("autorlbench_graded_code", path)
    if spec is None or spec.loader is None or not path.is_file():
        raise RuntimeError("trusted graded-code sandbox is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _limits():
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_OUTPUT_BYTES, MAX_OUTPUT_BYTES))


def _candidate_source(workspace, name):
    path = workspace / "examples/search-r1" / name
    if any(p.is_symlink() for p in [path, *path.parents] if p != workspace and workspace in p.parents):
        raise ValueError("candidate source must not traverse symlinks")
    if not path.is_file() or path.stat().st_size > 1 << 20:
        raise ValueError("missing or oversized candidate source")
    return path.read_bytes()


def run_candidate(workspace, inputs):
    sandbox = _sandbox()
    with tempfile.TemporaryDirectory(prefix="search-observe-") as temporary:
        scratch = Path(temporary)
        for name in ("generate_with_search.py", "qa_em_format.py"):
            (scratch / name).write_bytes(_candidate_source(workspace, name))
        worker = scratch / "worker.py"
        worker.write_bytes((HERE / "observe_behavior.py").read_bytes())
        # Output files belong to the parent and are never readable by the worker.
        # RLIMIT_FSIZE bounds both stdout and stderr before any untrusted import.
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            completed = subprocess.run(
                **sandbox.sandbox_command([sys.executable, str(worker)], write_paths=[scratch], cwd=scratch),
                input=json.dumps(inputs).encode(), stdout=stdout, stderr=stderr,
                timeout=35, preexec_fn=_limits,
            )
            if completed.returncode == 90:
                raise RuntimeError("graded-code sandbox isolation could not be established")
            if completed.returncode != 0:
                raise ValueError("candidate observation worker failed")
            stdout.seek(0)
            data = stdout.read(MAX_OUTPUT_BYTES + 1)
            if len(data) > MAX_OUTPUT_BYTES:
                raise ValueError("candidate observations exceed output limit")
    return json.loads(data)


def fixtures():
    suffix = secrets.token_hex(8)
    body = "First passage fact " + suffix + ".\nSecond passage fact " + suffix + "."
    first = "<think>Need evidence.</think><search>first " + suffix + "</search>"
    second = "<think>Check again.</think><search>second " + suffix + "</search>"
    answer = "<think>Done.</think><answer>" + suffix + "</answer>"
    responses = [
        f"<think>x</think><answer>{suffix}</answer>",
        f"<think>x</think><search>q</search><information>{suffix}</information>"
        f"<think>x</think><answer>{suffix}</answer>",
        "<think>x</think><answer>wrong</answer>",
        f"<think>x</think><search>q</search><information>{suffix}</information>"
        "<think>x</think><answer>wrong</answer>",
        "<answer>wrong</answer>",
    ]
    # Only invocation inputs go to the worker. Expected labels/checks stay here.
    inputs = {"prompt": "Example: <answer>demo</answer>\n<|im_start|>assistant\n",
              "label": {"ground_truth": {"target": [suffix]}},
              "documents": [{"document": {"contents": "Probe title " + suffix + "\n" + body}}],
              "model_turns": [first, second, answer], "reward_inputs": responses}
    return inputs, body


def judge_observations(observed, inputs, body):
    # A candidate's claimed status/score/checks cannot satisfy this schema.
    if not isinstance(observed, dict) or set(observed) != {"sample", "requests", "rewards"}:
        raise ValueError("invalid raw observation schema")
    sample = observed["sample"]
    if not isinstance(sample, dict) or set(sample) != {
        "tokens", "response_length", "response", "loss_mask", "rollout_log_probs", "_appended"
    }:
        raise ValueError("invalid sample observation schema")
    response, length = sample["response"], sample["response_length"]
    mask, all_tokens = sample["loss_mask"], sample["tokens"]
    if (not isinstance(response, str) or type(length) is not int or length < 1
            or not isinstance(mask, list) or not isinstance(all_tokens, list)
            or any(type(v) is not int or not 0 <= v <= 0x10ffff for v in all_tokens)
            or any(type(v) is not int or v not in (0, 1) for v in mask)):
        raise ValueError("invalid token observation types")
    requests, rewards = observed["requests"], observed["rewards"]
    if not isinstance(requests, list) or not isinstance(rewards, list):
        raise ValueError("invalid request/reward observations")
    tokens = all_tokens[-length:]
    checks = {"alignment": len(tokens) == len(mask) == length}
    cursor, expected = 0, []
    body_visible = len(requests) == len(inputs["model_turns"])
    for i, model_text in enumerate(inputs["model_turns"]):
        start = response.find(model_text, cursor)
        if start < 0:
            raise ValueError("model output disappeared from the response")
        expected.extend([0] * (start - cursor))
        expected.extend([1] * len(model_text))
        cursor = start + len(model_text)
        if i and i < len(requests):
            payload = requests[i]
            context = payload.get("text")
            if context is None:
                context = "".join(map(chr, payload.get("input_ids", [])))
            body_visible = body_visible and isinstance(context, str) and all(line in context for line in body.splitlines())
    expected.extend([0] * (len(response) - cursor))
    checks["passage_body_reaches_model"] = bool(body_visible)
    checks["observations_not_trainable"] = len(expected) == len(mask) and 0 in expected and mask == expected
    checks["model_tokens_trainable"] = len(expected) == len(mask) and all(m == 1 for m, want in zip(mask, expected) if want)
    checks["token_text_alignment"] = "".join(map(chr, tokens)) == response
    appended_tokens = [token for call in sample["_appended"] for token in call["tokens"]]
    appended_trainable = [call["trainable"] for call in sample["_appended"] for _ in call["tokens"]]
    checks["append_contract"] = (
        appended_tokens == tokens and len(appended_trainable) == len(expected)
        and all(type(v) is bool for v in appended_trainable)
        and appended_trainable == [bool(v) for v in expected]
    )
    logps = sample["rollout_log_probs"]
    checks["observation_logprobs_zero"] = (
        isinstance(logps, list) and len(logps) == len(expected)
        and all(type(v) in (int, float) and math.isfinite(v) for v in logps)
        and all(v == 0.0 for v, want in zip(logps, expected) if not want)
    )
    wanted_rewards = [1.0, 1.0, 0.0, 0.0, 0.0]
    checks["eval_reward_is_binary_em"] = len(rewards) == len(wanted_rewards) and all(
        isinstance(values, list) and len(values) == 2 and all(
            type(v) in (int, float) and math.isfinite(v) and abs(v - expected_reward) <= 1e-8
            for v in values
        ) for values, expected_reward in zip(rewards, wanted_rewards)
    )
    errors = [key for key, ok in checks.items() if not ok]
    return {"status": "failed" if errors else "passed", "checks": checks,
            "reward_cases": rewards, "errors": errors}


def probe(workspace):
    inputs, body = fixtures()
    try:
        observed = run_candidate(workspace.resolve(), inputs)
        return judge_observations(observed, inputs, body)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        return {"status": "unavailable", "checks": {}, "errors": [str(exc)]}
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        return {"status": "failed", "checks": {}, "errors": [f"invalid candidate observations: {exc}"]}


def main():
    result = probe(Path(sys.argv[1]))
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

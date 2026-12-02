"""Trusted conversion of public worker measurements into private scoring inputs."""
from __future__ import annotations

import json
import math
import os
import stat


def public_request(capture, spec):
    # Explicit projection: additions to the observer record stay private.
    fields = ("name", "images", "messages", "prompt_ids", "response_ids")
    return {"mm_processor_kwargs": dict(spec["mm_processor_kwargs"]),
            "records": [{key: row[key] for key in fields} for row in capture["records"]]}


def read_measurements(path, limit=4 * 1024 * 1024):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("duplicate measurement key")
            value[key] = item
        return value

    def constant(_):
        raise ValueError("non-finite measurement")

    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("measurements must be a regular file")
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("measurement output exceeds limit")
    return json.loads(payload, object_pairs_hook=unique, parse_constant=constant)


def _ints(value):
    return isinstance(value, list) and all(type(item) is int for item in value)


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _positions(value, count):
    # Match the production engine's supported [1,L], [3,1,L], [4,1,L]
    # layouts, while rejecting broadcasting and malformed/ragged tensors.
    if isinstance(value, list) and len(value) == 1 and _ints(value[0]):
        value = [value, value, value]
    if not isinstance(value, list) or len(value) not in (3, 4):
        raise ValueError("unexpected engine position dimensions")
    for axis in value:
        if not isinstance(axis, list) or len(axis) != 1 or not _ints(axis[0]) or len(axis[0]) != count:
            raise ValueError("unexpected engine position dimensions")
    return [axis[0] for axis in value[-3:]]


def compare_measurements(measured, capture, spec):
    if not isinstance(measured, dict) or set(measured) != {"records"}:
        raise ValueError("worker must return only raw measurements")
    rows = measured["records"]
    if not isinstance(rows, list) or len(rows) != len(spec["cases"]):
        raise ValueError("missing or unexpected measurement cases")
    expected = {row["name"]: row for row in capture["records"]}
    if set(expected) != set(spec["cases"]) or len(expected) != len(capture["records"]):
        raise ValueError("invalid trusted capture cases")
    seen, compared = set(), []
    fields = {"name", "response_ids", "prompt_ids", "trainer_logps", "image_grid_thw", "model_positions"}
    for row in rows:
        if not isinstance(row, dict) or set(row) != fields:
            raise ValueError("worker returned scoring fields or invalid measurements")
        name = row["name"]
        if not isinstance(name, str) or name not in expected or name in seen:
            raise ValueError("missing, duplicated, or unexpected cases")
        seen.add(name)
        ref = expected[name]
        for key in ("prompt_ids", "response_ids"):
            if not _ints(row[key]) or row[key] != ref[key]:
                raise ValueError("trainer and rollout tokenization differ")
        if len(row["response_ids"]) != spec["response_tokens"]:
            raise ValueError("wrong response token count")
        grid = row["image_grid_thw"]
        if grid is not None and (not isinstance(grid, list) or any(
                not _ints(axis) or len(axis) != 3 for axis in grid)):
            raise ValueError("invalid image grid")
        if grid != ref["image_grid_thw"]:
            raise ValueError("rollout/trainer image grid mismatch")
        logps = row["trainer_logps"]
        if not isinstance(logps, list) or len(logps) != spec["response_tokens"] or not all(
                _finite(x) for x in logps):
            raise ValueError("non-finite or misaligned trainer logprobs")
        count = len(ref["prompt_ids"]) + len(ref["response_ids"])
        actual = _positions(row["model_positions"], count)
        canonical = _positions(ref["expected_positions"], count)
        difference = max(abs(x - y) for a, b in zip(actual, canonical, strict=True)
                         for x, y in zip(a, b, strict=True))
        compared.append({"name": name, "response_ids": ref["response_ids"],
                         "vllm_logps": ref["vllm_logps"], "trainer_logps": logps,
                         "engine_vs_reference_positions_max_diff": difference})
    return {"records": compared}

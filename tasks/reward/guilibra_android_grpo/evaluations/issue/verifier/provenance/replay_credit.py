"""Reproduce the two training defects from the archived run with Python 3.11+.

This is a reviewer check. It never reads or grades a solver's answer.
"""

import contextlib
import io
import json
import math
import random
import runpy
import struct
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4] / "workspace"
EVIDENCE = ROOT / "evidence"


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def read_lines(name):
    return list(map(json.loads, (EVIDENCE / name).read_text().splitlines()))


def tied_reduction(values):
    # This binary32 accumulation order matches the archived x86 driver.
    # A different local reduction can return exactly zero for the same values.
    assert len(values) == 8 and len(set(values)) == 1
    total = 0.0
    for value in values:
        total = f32(total + value)
    mean = f32(total / len(values))
    sd = f32(math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)))
    z = f32((values[0] - mean) / f32(sd + 1e-6))
    weight = min(1.0, max(0.0, f32(0.5 + f32(1.5 * mean)))) if z < 0 else 1.0
    return mean, sd, f32(z * weight)


def score_frames(score, data, prompt, text):
    gt = prompt["answer"]
    w, h = gt["image_width"], gt["image_height"]
    # Reconstruct the PIL frame before the image processor rounds to a grid.
    area = w * h
    scale = math.sqrt(min(data["max_pixels"], max(area, data["min_pixels"])) / area)
    resized = int(w * scale), int(h * scale)

    def reward(frame):
        truth = dict(
            gt,
            image_width_new=frame[0],
            image_height_new=frame[1],
            is_grounding="write" not in prompt["system_prompt"].lower(),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            result = score({"response": text, "ground_truth": truth})
        return f32(result["overall"])

    return reward(resized), reward((w, h))


def main():
    if not __debug__:
        raise ValueError("Run with Python assertions enabled")
    scorer = runpy.run_path(str(ROOT / "EasyR1/examples/reward_function/r1gui.py"))
    config = json.loads((EVIDENCE / "config.json").read_text())
    alg = config["algorithm"]
    assert alg["adv_estimator"] == "grpo_weighted_positive_negative" and alg["use_kl_loss"]
    assert (alg["weighted_posneg_base"], alg["weighted_posneg_coef"]) == (0.5, 1.5)
    prompts = {p["screenshot_sha256"]: p for p in read_lines("train-prompts.jsonl")}
    assert len(prompts) == 24
    random.seed(1)
    changes, in_display, native_ties, device_ties = [], [], [], []
    for step in (1, 2, 3):
        batch = json.loads((EVIDENCE / f"batch-{step}.json").read_text())
        responses = read_lines(f"responses-{step}.jsonl")
        assert len(batch) == 64
        groups = defaultdict(list)
        for i, (entry, response) in enumerate(zip(batch, responses, strict=True)):
            key = entry["screenshot_sha256"]
            assert entry["uid"] == response["uid"]
            assert key == response["screenshot_sha256"] and i == response["sample_in_batch"]
            prompt = prompts[key]
            text = response["response"]
            actual, device = score_frames(scorer["compute_score"], config["data"], prompt, text)
            assert actual == entry["score"] == entry["reward"]
            if actual != device:
                assert actual > device and scorer["extract_action"](text).lower() == "click"
                (x, y), valid = scorer["extract_coord"](text)
                assert valid
                changes.append((step, prompt["row"], i))
                gt = prompt["answer"]
                if 0 <= x < gt["image_width"] and 0 <= y < gt["image_height"]:
                    in_display.append((prompt["row"], x, y))
            groups[entry["uid"]].append((entry, prompt["row"], device))

        assert len(groups) == 8
        for group in groups.values():
            assert len(group) == 8 and len({row for _, row, _ in group}) == 1
            row = group[0][1]
            values = [entry["reward"] for entry, _, _ in group]
            tokens = sum(len(entry["ids"]) for entry, _, _ in group)
            if len(set(values)) == 1:
                mean, sd, adv = tied_reduction(values)
                assert adv < 0 and all(entry["advantage"] == adv for entry, _, _ in group)
                native_ties.append((step, row, tokens))
                denom = sum(len(r["ids"]) for r in batch)
                print("Native tied group", row, "reward", values[0], "mean", mean, "std", sd, "advantage", adv)
                print("Affected tokens", tokens, "of", denom, "ratio-one policy loss contribution", -adv * tokens / denom)
            if len({device for _, _, device in group}) == 1:
                device_ties.append((step, row, tokens))

    assert len(changes) == 11 and {row for _, row, _ in changes} == {0, 6, 9}
    assert sorted(in_display) == [(6, 78, 83), (6, 89, 83), (6, 96, 81), (6, 97, 80), (9, 269, 110)]
    assert native_ties == [(3, 22, 970)]
    assert sorted(device_ties) == [(3, 0, 923), (3, 9, 872), (3, 22, 970)]
    print("Score changes (step, prompt row, sample)", changes)
    print("In-display flips (prompt row, x, y)", in_display)
    print("Ties after changing only coordinates (step, prompt row, tokens)", sorted(device_ties))


if __name__ == "__main__":
    main()

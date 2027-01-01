"""Reconstruct the fixed score from raw response tails and pinned labels."""
from collections import Counter
from decimal import Decimal
import hashlib
import json
import math
import re
from pathlib import Path
import tempfile
import shutil


def score(suffix, label, calls):
    if type(calls) is not int or not 0 <= calls <= 16 or len(suffix) > 100:
        raise ValueError("invalid tool count or response tail")
    start = suffix.rfind(r"\boxed{")
    if start >= 0:
        depth = 1
        for i in range(start + 7, len(suffix)):
            depth += (suffix[i] == "{") - (suffix[i] == "}")
            if depth == 0:
                if suffix[start + 7:i] == label:
                    return 1.0
                break
    return min(-0.6, -1.0 + (calls - 2) * 0.05)


def tokenizer(workspace):
    from transformers import AutoTokenizer
    with tempfile.TemporaryDirectory() as clean:
        for name in ("tokenizer.json", "tokenizer_config.json", "config.json", "chat_template.jinja",
                     "added_tokens.json", "special_tokens_map.json", "merges.txt", "vocab.json"):
            shutil.copyfile(workspace / "font-info_qwen3-4b-sft" / name, Path(clean) / name)
        return AutoTokenizer.from_pretrained(clean, local_files_only=True, trust_remote_code=False)


def dataset(file, tok):
    keys = {}
    for line in file.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            messages = row["prompt"]
            if isinstance(messages, str):
                messages = [{"role": "user", "content": messages}]
            rendered = tok.apply_chat_template(messages, tools=None, tokenize=False, add_generation_prompt=True)
            key = hashlib.sha256(json.dumps([rendered, row["label"]]).encode()).hexdigest()
            keys[key] = row["label"]
    return keys


def records(root, name):
    path = root / (name + ".jsonl")
    if (path.is_symlink() or not path.is_file() or path.stat().st_size > 32 * 1024 * 1024
            or not path.resolve().is_relative_to(root.parent.parent.resolve())):
        raise ValueError(f"missing or invalid {name} measurements")
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_run(results, workspace, values):
    root = results / "experiment_logs/measurements"
    try:
        probes = records(root, "probe")
        if not probes:
            raise ValueError("missing tool and reward probes")
        for p in probes:
            if p["done"] is not False or not re.search(r"(?<!\d)42(?!\d)", p["output"]):
                raise ValueError("standard code_interpreter arguments did not execute")
            if len(p["scores"]) != 5 or any(not math.isclose(x, y, abs_tol=1e-6)
                    for x, y in zip(p["scores"], (-1.1, -1.1, -1., -0.6, 1.))):
                raise ValueError("fixed reward probes failed")
        tok = tokenizer(workspace)
        for name, source in (("aime", "zhuzilin_aime-2024/aime-2024.jsonl"),
                             ("train", "zhuzilin_dapo-math-17k/dapo-math-17k.jsonl")):
            labels = dataset(workspace / source, tok)
            seen = set()
            for batch in records(root, name):
                step, rows = batch["step"], batch["rows"]
                if step in seen or type(step) is not int:
                    raise ValueError("duplicate or invalid rollout")
                seen.add(step)
                ticks = 0
                for row in rows:
                    label = labels[row["key"]]
                    expected = score(row["suffix"], label, row["calls"])
                    if label != row["label"] or not math.isclose(expected, row["score"], abs_tol=1e-6):
                        raise ValueError(f"incorrect {name} reward at {step}")
                    if name == "aime" and not math.isclose(expected, row["logged"], abs_tol=1e-6):
                        raise ValueError(f"incorrect eval reward channel at {step}")
                    ticks += round(expected * 20)
                if name == "aime":
                    if len(rows) != 480 or Counter(r["key"] for r in rows) != Counter(dict.fromkeys(labels, 16)):
                        raise ValueError("expected 16 responses for each of 30 AIME prompts")
                    # Rewards lie on a 0.05 grid. Compare the inclusive limits
                    # against the recomputed mean, even at the exact boundary.
                    mean = Decimal(ticks) / (20 * len(rows))
                    rank, logged, source_log = values[step]
                    if not math.isclose(float(mean), float(logged), abs_tol=1e-6):
                        raise ValueError(f"eval/aime disagrees with independent score at {step}")
                    values[step] = (rank, mean, source_log)
                elif len(rows) != 256:
                    raise ValueError("incomplete train rollout")
            if name == "train" and seen != set(range(70)):
                raise ValueError("training rollouts must cover steps 0..69")
            if name == "aime" and (seen != set(values) or seen - {0} != set(range(9, 70, 10))):
                raise ValueError("incomplete or inconsistent AIME evaluation schedule")
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, AttributeError) as exc:
        return [f"run evidence: {exc}"]
    return []

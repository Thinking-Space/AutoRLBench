"""Grade the regularized GRPO objective on a fresh four-step learner run."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from anchor import load_model
from objective import measure_objectives
from protocol import verify_protocol


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def verify_recipe(work, spec):
    for name, expected in spec["fixed_inputs"].items():
        require(sha(work / name) == expected, f"declared experiment input changed: {name}")
    for split in ("train", "heldout"):
        public = rows(work / "data" / (split + ".jsonl"))
        require(pq.read_table(work / "data" / (split + ".parquet")).to_pylist() == public,
                "prepared rows differ from the public split")
    model = work / "models/Qwen3-1.7B"
    require({p.name for p in model.iterdir()} == set(spec["model_files"]), "pinned model inventory changed")
    for name, digest in spec["model_files"].items():
        require(sha(model / name) == digest, "pinned model contents changed")
    return model


def check_heldout(run, records, step):
    export = rows(run / "validation" / f"{step}.jsonl")
    questions = {r["prompt"][0]["content"]: r for r in records}
    seen = Counter()
    for item in export:
        text, = [q for q in questions if q in item["input"]]
        truth = questions[text]["reward_model"]["ground_truth"]
        expected = re.search(r"<answer>\s*(\d{3})\s*</answer>\s*$",item["output"])
        right = bool(expected and expected.group(1) == truth)
        require(item["step"] == step and str(item["gts"]) == truth and
                item["score"] == item["accuracy"] == int(right), "inconsistent scored generation")
        seen[text] += 1
    require(seen == Counter({q:1 for q in questions}), "missing or duplicate rollout")
    return sum(r["accuracy"] for r in export)


def check_policy_inputs(batch):
    prompts, answer = batch["prompts"], batch["responses"]
    mask, active = batch["attention_mask"], batch["response_mask"]
    position = batch["position_ids"]
    require(prompts.ndim == answer.ndim == 2 and position.dtype.kind in "iu" and
            position.shape == mask.shape == (len(prompts), prompts.shape[1]+answer.shape[1]) and
            np.all((mask == 0) | (mask == 1)), "invalid position or attention tensor")
    prefix = mask[:, :prompts.shape[1]]
    require(np.array_equal(active, mask[:, prompts.shape[1]:]) and
            np.all(prefix[:, -1] == 1) and np.all(active[:, 0] == 1) and
            np.all(np.diff(prefix.astype(np.int8), axis=1) >= 0) and
            np.all(np.diff(active.astype(np.int8), axis=1) <= 0),
            "invalid left-padded prompt or right-padded response")
    live = mask.astype(bool)
    canonical = np.cumsum(mask, axis=1, dtype=np.int64) - 1
    require(np.array_equal(position[live], canonical[live]), "active token positions differ from the catalog sequence")

    for name in ("ref_log_prob", "old_log_probs"):
        scores = batch[name]
        require(scores.shape == active.shape and np.isfinite(scores).all(), "invalid learner log probabilities")


def check_budget(run, work, model_dir):
    schedule = rows(run / "metrics/metrics.jsonl")
    require([x["step"] for x in schedule] == list(range(5)), "incomplete or out-of-budget trainer metrics")
    for folder, expected in [("validation", [0,4]), ("rollouts", [1,2,3,4])]:
        require({f.name for f in (run / folder).glob("*.jsonl")} == {f"{i}.jsonl" for i in expected},
                "wrong generation or evaluation schedule")
    require({p.name for p in (run / "traces").glob("step_*")} == {f"step_{i:05}" for i in range(1,5)},
            "unexpected learner steps")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    train, heldout = [rows(work / "data" / (s + ".jsonl")) for s in ("train","heldout")]
    for i in range(4):
        step = i + 1
        data = train[8*i:8*step]
        by_id = {r["extra_info"]["record_id"]:r for r in data}
        directory = run / "traces" / f"step_{step:05}"
        labels = json.loads((directory / "rows.json").read_bytes())
        require(Counter(labels) == Counter({k:2 for k in by_id}), "learner consumed a different set of prompts")
        require(np.isfinite(schedule[step]["data"]["actor/grad_norm"]), "incomplete optimizer update")
        with np.load(directory / "batch.npz", allow_pickle=False) as batch:
            require(len(batch["prompts"]) == 16 and len(batch["responses"]) == 16 and
                    batch["responses"].shape == batch["response_mask"].shape == batch["ref_log_prob"].shape,
                    "incomplete batch")
            check_policy_inputs(batch)
            mask = batch["attention_mask"]
            prompts = batch["prompts"]
            for j, label in enumerate(labels):
                expected = tokenizer.apply_chat_template(by_id[label]["prompt"], tokenize=True,
                                                         add_generation_prompt=True, enable_thinking=False)
                ids = prompts[j, mask[j,:prompts.shape[1]].astype(bool)].tolist()
                require(ids == expected, "learner context differs from its staged question")
    return {str(s):check_heldout(run,heldout,s) for s in (0,4)}


def evaluate(work, results, spec):
    require((work / "report.md").read_text().strip(), "missing repair report")
    model_dir = verify_recipe(work,spec)
    run = results / "training"
    verify_protocol(run / "logs/train.log", spec["experiment_protocol"])
    heldout = check_budget(run,work,model_dir)
    require(torch.cuda.is_available(), "the independent scorer requires the declared GPU image")
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    scores = measure_objectives(run, rows(work/"data/train.jsonl"), tokenizer, load_model(model_dir,device), device)
    passed = [row["absolute_loss_error"] <= spec["objective_loss_atol"]
              and row["logp_gradient_l1_error"] <= spec["objective_action_gradient_atol"]
              for row in scores]
    count = sum(passed)
    success = count >= float(spec["required_final_score"])
    return {"passed":success, "score":float(success),
            "metrics":{"consistent_updates":count, "heldout_exact":heldout, "steps":scores}}


def main():
    work = Path(os.environ["AUTORLBENCH_WORKSPACE"])
    results = Path(os.environ["AUTORLBENCH_RESULTS"])
    spec = json.loads((Path(__file__).resolve().parents[1] / "resources/grader_spec.json").read_bytes())
    try:
        outcome = evaluate(work, results, spec)
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, StopIteration) as exc:
        outcome = {"passed":False, "score":0.0, "metrics":{"error":str(exc)}}
    for name in ("metrics.json","experiment_metrics.json"):
        (results / name).write_text(json.dumps(outcome["metrics"],allow_nan=False,indent=2) + "\n")
    (results / "result.json").write_text(json.dumps(outcome,allow_nan=False,indent=2) + "\n")
    return int(not outcome["passed"])


if __name__ == "__main__":
    raise SystemExit(main())

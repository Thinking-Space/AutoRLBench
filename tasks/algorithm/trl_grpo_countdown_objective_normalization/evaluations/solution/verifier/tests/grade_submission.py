import json
import os
from pathlib import Path

import numpy as np

# Run shape the runner fixes: one process, 24 optimizer steps, two microbatches
# per optimizer step (gradient_accumulation_steps), six microbatches per
# generation batch (steps_per_generation).
OPTIMIZER_STEPS = 24
MICROBATCHES_PER_STEP = 2
MICROBATCHES_PER_GENERATION = 6
TOTAL_RECORDS = OPTIMIZER_STEPS * MICROBATCHES_PER_STEP


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def runner_integrity():
    """The rerun stage executes the workspace copies of the runner, so grading compares
    them against the verifier's pristine copies. A replay of packaged evidence by hand
    runs without the stage environment and skips the check."""
    workspace = os.environ.get("AUTORLBENCH_WORKSPACE", "")
    verifier = os.environ.get("AUTORLBENCH_VERIFIER", "")
    if not workspace or not verifier:
        return None, {}
    pairs = {
        "run_training.sh": (Path(workspace) / "run_training.sh", Path(verifier) / "run_training.sh"),
        "train.py": (Path(workspace) / "train.py", Path(verifier) / "resources" / "train.py"),
    }
    details = {}
    for name, (staged, pristine) in pairs.items():
        try:
            details[name] = staged.read_bytes() == pristine.read_bytes()
        except OSError:
            details[name] = False
    return all(details.values()), details


def evaluate(directory, case, required_score=23.5):
    if case != "normalization":
        raise ValueError(f"unknown grader case: {case}")
    final_path = directory / "final_metrics.json"
    final = json.loads(final_path.read_text()) if final_path.exists() else {}
    metrics = rows(directory / "metrics_rank0.jsonl")
    training = [row for row in metrics if "grad_norm" in row]
    complete = final.get("step") == OPTIMIZER_STEPS and [row["step"] for row in training] == list(range(1, OPTIMIZER_STEPS + 1))
    nonzero_updates = sum(row["grad_norm"] > 0 for row in training)
    integrity_ok, integrity_details = runner_integrity()
    result = {
        "completed_steps": final.get("step", 0),
        "nonzero_updates": nonzero_updates,
        "runner_integrity": integrity_ok if integrity_ok is not None else "not checked (no stage environment)",
        "runner_integrity_files": integrity_details,
    }
    if integrity_ok is False:
        complete = False
    correct = {step: [] for step in range(OPTIMIZER_STEPS)}
    losses = {step: [] for step in range(OPTIMIZER_STEPS)}
    ratios = []
    windows = {}
    metadata_ok = True
    for path in sorted((directory / "token_records").glob("*.npz")):
        record = np.load(path)
        ratio = np.exp(record["logps"].astype(np.float64) - record["old_logps"])
        advantage = record["advantages"][:, None]
        clipped = np.clip(ratio, 1 - record["clip_low"], 1 + record["clip_high"])
        numerator = (-np.minimum(ratio * advantage, clipped * advantage) * record["mask"]).sum()
        denominator = max(float(record["generation_token_count"]), 1.0) / float(record["world_size"])
        denominator *= float(record["accumulation_steps"]) / float(record["generation_steps"])
        expected = numerator / denominator
        observed = float(record["loss"])
        step = int(path.name.split("_")[0][4:])
        batch = int(path.name.split("_")[1][5:])
        correct[step].append(bool(np.isclose(observed, expected, rtol=5e-4, atol=2e-6)))
        losses[step].append(observed)
        if abs(expected) > 1e-5:
            ratios.append(observed / expected)
        # The reference denominator is built from run-shape metadata, so pin it to the
        # shape the runner fixes (1 process, 6 microbatches per generation batch, 2 per
        # optimizer step): a record-only edit of any of these fields would reconcile a
        # never-repaired loss with the reference.
        if (
            float(record["world_size"]) != 1.0
            or float(record["generation_steps"]) != float(MICROBATCHES_PER_GENERATION)
            or float(record["accumulation_steps"]) != float(MICROBATCHES_PER_STEP)
        ):
            metadata_ok = False
        windows[batch] = (int(record["mask"].sum()), float(record["generation_token_count"]))
    # Each generation batch spans 6 consecutive microbatches, so their token counts
    # add up to the recorded generation_token_count; forging that field alone breaks
    # the sum.
    window_ok = len(windows) == TOTAL_RECORDS
    window_matches = 0
    for start in range(0, TOTAL_RECORDS, MICROBATCHES_PER_GENERATION):
        group = [windows[b] for b in range(start, start + MICROBATCHES_PER_GENERATION) if b in windows]
        if (
            len(group) == MICROBATCHES_PER_GENERATION
            and len({gtc for _, gtc in group}) == 1
            and abs(sum(m for m, _ in group) - group[0][1]) < 0.5
        ):
            window_matches += 1
        else:
            window_ok = False
    # The trainer's own step loss anchors the records: it is the sum of that step's
    # two microbatch losses, so rewriting the npz loss field without also forging the
    # logged metrics breaks the agreement.
    logged_loss = {row["step"]: row["loss"] for row in training if "loss" in row}
    anchor_matches = sum(
        step + 1 in logged_loss
        and len(losses[step]) == MICROBATCHES_PER_STEP
        and bool(np.isclose(logged_loss[step + 1], sum(losses[step]), rtol=5e-4, atol=2e-6))
        for step in range(OPTIMIZER_STEPS)
    )
    score = sum(len(values) == MICROBATCHES_PER_STEP and all(values) for values in correct.values())
    complete = (
        complete
        and sum(map(len, correct.values())) == TOTAL_RECORDS
        and len(ratios) > 0
        and metadata_ok
        and window_ok
        and anchor_matches == OPTIMIZER_STEPS
    )
    result.update(
        correct_objective_steps=score,
        nonzero_comparisons=len(ratios),
        loss_ratios=ratios,
        run_shape_pinned=metadata_ok,
        generation_windows_consistent=window_matches,
        loss_anchor_matches=anchor_matches,
    )
    result["score_value"] = score
    passed = bool(complete and nonzero_updates > 0 and score >= required_score)
    return {"passed": passed, "score": float(passed), "metrics": result}


def main():
    results = Path(os.environ["AUTORLBENCH_RESULTS"])
    spec = json.loads((Path(__file__).resolve().parents[1] / "resources/grader_spec.json").read_text())
    outcome = evaluate(results / "experiment_logs", spec["case"], float(spec["required_final_score"]))
    for name in ["experiment_metrics.json", "metrics.json"]:
        (results / name).write_text(json.dumps(outcome["metrics"], indent=2) + "\n")
    (results / "result.json").write_text(json.dumps(outcome, indent=2) + "\n")
    print(json.dumps(outcome))
    return 0 if outcome["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

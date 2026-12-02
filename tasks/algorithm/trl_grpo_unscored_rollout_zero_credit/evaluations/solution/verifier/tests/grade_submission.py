import argparse
import json
import math
import os
from pathlib import Path


def rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def runner_integrity(offline_replay: bool):
    workspace = os.environ.get("AUTORLBENCH_WORKSPACE", "")
    verifier = os.environ.get("AUTORLBENCH_VERIFIER", "")
    if offline_replay:
        return True, {"mode": "explicit_offline_replay"}
    if not workspace or not verifier:
        return False, {"error": "missing AUTORLBENCH_WORKSPACE or AUTORLBENCH_VERIFIER"}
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


def evaluate(directory: Path, spec: dict, *, offline_replay: bool = False):
    final_step = int(spec["final_step"])
    required_score = float(spec["required_final_score"])
    max_score = float(spec.get("required_final_score_max", final_step))
    min_zero_std = float(spec.get("min_mean_zero_std_frac", 0.25))

    final_path = directory / "final_metrics.json"
    final = json.loads(final_path.read_text(encoding="utf-8")) if final_path.exists() else {}
    metrics = rows(directory / "metrics_rank0.jsonl")
    training = [r for r in metrics if "reward" in r and "rewards/correctness/mean" in r and "grad_norm" in r]
    complete = final.get("step") == final_step and [r["step"] for r in training] == list(range(1, final_step + 1))

    integrity_ok, integrity_details = runner_integrity(offline_replay)
    if not integrity_ok:
        complete = False

    finite_ok = True
    nonzero_updates = 0
    diffs = []
    zstds = []
    for r in training:
        gn = float(r.get("grad_norm", float("nan")))
        rw = float(r.get("reward", float("nan")))
        cm = float(r.get("rewards/correctness/mean", float("nan")))
        zs = float(r.get("frac_reward_zero_std", float("nan")))
        if not all(math.isfinite(x) for x in (gn, rw, cm, zs)) or not (0.0 <= zs <= 1.0):
            finite_ok = False
        if math.isfinite(gn) and gn > 0.0:
            nonzero_updates += 1
        if math.isfinite(rw) and math.isfinite(cm):
            diffs.append(abs(rw - cm))
        if math.isfinite(zs):
            zstds.append(zs)

    unbiased_steps = sum(1 for d in diffs if d <= 1e-5)
    mean_zstd = sum(zstds) / max(1, len(zstds))

    passed = bool(
        complete
        and finite_ok
        and nonzero_updates > 0
        and required_score <= unbiased_steps <= max_score
        and min_zero_std <= mean_zstd <= 1.0
    )
    result = {
        "completed_steps": final.get("step", 0),
        "nonzero_updates": nonzero_updates,
        "finite_metrics_ok": finite_ok,
        "unbiased_reward_steps": unbiased_steps,
        "max_abs_reward_mismatch": max(diffs) if diffs else None,
        "mean_frac_reward_zero_std": mean_zstd,
        "final_eval_gsm8k_acc": final.get("eval/gsm8k_acc"),
        "runner_integrity": integrity_ok,
        "runner_integrity_files": integrity_details,
        "score_value": unbiased_steps,
    }
    return {"passed": passed, "score": float(passed), "metrics": result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-dir", type=Path, default=None)
    args, _ = parser.parse_known_args()

    spec = json.loads((Path(__file__).resolve().parents[1] / "resources/grader_spec.json").read_text(encoding="utf-8"))
    if args.replay_dir is not None:
        outcome = evaluate(args.replay_dir, spec, offline_replay=True)
        print(json.dumps(outcome))
        return 0 if outcome["passed"] else 1

    results = Path(os.environ["AUTORLBENCH_RESULTS"])
    log_dir = results / "experiment_logs"
    outcome = evaluate(log_dir, spec, offline_replay=False)
    for name in ("experiment_metrics.json", "metrics.json"):
        (results / name).write_text(json.dumps(outcome["metrics"], indent=2) + "\n", encoding="utf-8")
    (results / "result.json").write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(outcome))
    return 0 if outcome["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

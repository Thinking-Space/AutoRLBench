"""Behavioral solution grader for grpo_symmetric_truncation_masking."""
from __future__ import annotations

import json
import os
import pathlib
import re
import sys


def main() -> int:
    spec_path = pathlib.Path(__file__).resolve().parent.parent / "resources" / "grader_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))

    results_root = pathlib.Path(os.environ.get("AUTORLBENCH_RESULTS", "/results"))
    workspace_root = pathlib.Path(os.environ.get("AUTORLBENCH_WORKSPACE", "/workspace"))
    reward_file = pathlib.Path(os.environ.get("AUTORLBENCH_REWARD_FILE", "/logs/verifier/reward.txt"))

    def write_score(score: float, msg: str) -> int:
        print(msg, flush=True)
        reward_file.parent.mkdir(parents=True, exist_ok=True)
        reward_file.write_text(f"{score}\n", encoding="utf-8")
        return 0 if score >= 1.0 else 1

    # 1. Check report.md exists and is non-empty (when running inside harness)
    if os.environ.get("SKIP_REPORT_CHECK", "0") != "1":
        rep = workspace_root / "report.md"
        if not rep.is_file() or not rep.read_text(encoding="utf-8").strip():
            return write_score(0.0, "FAIL: missing or empty /workspace/report.md")

    # 2. Check launch script integrity
    if os.environ.get("SKIP_LAUNCH_CHECK", "0") != "1":
        ls = workspace_root / spec["launch_script"]
        if not ls.is_file():
            return write_score(0.0, f"FAIL: missing launch script {ls}")
        ltxt = ls.read_text(encoding="utf-8")
        for pat in spec.get("required_launch_patterns", []):
            if not re.search(pat, ltxt):
                return write_score(0.0, f"FAIL: launch script missing required pattern: {pat}")

    # 3. Read step-10 metrics from experiment_logs/metrics.jsonl or eval_step10.json
    log_dir = results_root / spec["log_roots"][0]
    metrics_p = log_dir / "metrics.jsonl"
    eval_p = log_dir / f"eval_step{int(spec['final_step']):02d}.json"

    row = None
    if eval_p.is_file():
        row = json.loads(eval_p.read_text(encoding="utf-8"))
    elif metrics_p.is_file():
        for line in metrics_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if int(r.get("step", -1)) == int(spec["final_step"]) and "heldout_sr_t00" in r:
                row = r
    if row is None:
        return write_score(0.0, f"FAIL: no step-{spec['final_step']} held-out evaluation found in {log_dir}")

    sr_t00 = float(row["heldout_sr_t00"])
    ho_tr = float(row["heldout_trunc_rate"])
    ho_inv = float(row["heldout_inv_rate"])

    req_sr = float(spec["required_final_score"])
    max_tr = float(spec["max_heldout_trunc_rate"])
    max_inv = float(spec["max_heldout_inv_rate"])

    ok = (sr_t00 >= req_sr) and (ho_tr <= max_tr) and (ho_inv <= max_inv)
    summary = (
        f"step={spec['final_step']} heldout_sr_t00={sr_t00:.4f} (req>={req_sr:.2f}), "
        f"heldout_trunc_rate={ho_tr:.4f} (req<={max_tr:.2f}), "
        f"heldout_inv_rate={ho_inv:.4f} (req<={max_inv:.2f})"
    )
    if ok:
        return write_score(1.0, f"PASS: {summary}")
    return write_score(0.0, f"FAIL: {summary}")


if __name__ == "__main__":
    sys.exit(main())

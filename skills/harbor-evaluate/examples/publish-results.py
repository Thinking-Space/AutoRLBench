#!/usr/bin/env python3
"""Publish a frozen Issue v2 result snapshot to README tables and site data.

No API calls, agent reruns, chart generation, or blog/style changes. Source
results, trace-data.js, trajectories, and Solution artifacts remain read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
AGENTS = {"codex": "Codex", "claude-code": "Claude Code", "qwen-code": "Qwen Code",
          "grok-build": "Grok Build", "dsh": "Dsh", "deepseek-harness": "Dsh"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(source, root, date):
    frozen = json.loads(source.read_text())
    registry_path = root / "page/trace-data.js"
    registry = json.JSONDecoder().raw_decode(
        registry_path.read_text().split("window.AUTORLBENCH_RUNS =", 1)[1].lstrip())[0]
    issues, solutions = frozen["rows"], frozen["solution_rows"]
    if solutions != [r for r in registry if r["level"] == "solution"]:
        raise ValueError("Solution records differ from the frozen registry")
    if {r["slug"]: r["catalog"] for r in issues} != {
        r["slug"]: r for r in registry if r["level"] == "issue"}:
        raise ValueError("Issue sources differ from the frozen registry")
    for rows, keys in [(issues, ("official_model", "task_id")), (solutions, ("model", "task"))]:
        if len({tuple(r[k] for k in keys) for r in rows}) != len(rows):
            raise ValueError("Select one official result per task/model before publishing")
    protocol = "autorlbench-issue-v2-strict-" + date.replace("-", "")
    updates = {}
    for r in issues:
        s = r["scores"]
        # The frozen export's eligible_issue_pass used core_pass. Validate its
        # provenance, but derive the published result from strict_pass below.
        legacy_eligible = int(s["core_pass"] and not r["catalog"].get("hacking"))
        if legacy_eligible != r["eligible_issue_pass"]:
            raise ValueError(f'Incorrect hacking exclusion for {r["slug"]}')
        if s["strict_pass"] not in (0, 1) or s["strict_pass"] != int(s["core_pass"] and s["fp"] == 0):
            raise ValueError(f'Inconsistent strict_pass for {r["slug"]}')
        if r["evaluation_status"] not in {"judged", "no_submitted_answer"}:
            raise ValueError(f'Unresolved evaluation for {r["slug"]}')
        eligible = int(s["strict_pass"] and not r["catalog"].get("hacking"))
        updates[r["slug"]] = {
            "passed": bool(eligible), "score": eligible, "corePass": s["core_pass"],
            "strictPass": s["strict_pass"], "defectRecall": s["defect_recall"],
            "tieredScore": s["tiered_score"], "evidenceScore": s["evidence_score"],
            "attribution": s["attribution"], "evaluationStatus": r["evaluation_status"],
            "scoringProtocol": protocol, "scoreMetric": "strict_pass", "faultCategory": r["fault_category"],
            "evaluatedAt": date,
            "previousResult": {"passed": r["catalog"]["passed"], "score": r["catalog"]["score"]},
        }
    leaderboard = []
    for model in sorted({r["official_model"] for r in issues}):
        ii = [r for r in issues if r["official_model"] == model]
        ss = [r for r in solutions if r["model"] == model]
        ip = sum(updates[r["slug"]]["score"] for r in ii)
        sp = sum(bool(r["passed"]) and not r.get("hacking", False) for r in ss)
        agents = {r["catalog"]["agent"] for r in ii}
        if len(agents) != 1 or not ss:
            raise ValueError(f"Ambiguous agent or missing Solution results: {model}")
        leaderboard.append(dict(model=model, agent=AGENTS[next(iter(agents))],
            issue_pass=ip, issue_tasks=len(ii), solution_pass=sp, solution_tasks=len(ss),
            issue=ip/len(ii), solution=sp/len(ss), overall=(ip+sp)/(len(ii)+len(ss))))
    leaderboard.sort(key=lambda r: (-r["overall"], r["model"]))
    for i, row in enumerate(leaderboard):
        row["rank"] = leaderboard[i-1]["rank"] if i and row["overall"] == leaderboard[i-1]["overall"] else i+1
    return {"metadata": {
        "date": date, "protocol": protocol, "source_sha256": sha(source),
        "registry_sha256": sha(registry_path), **frozen["protocol"],
        "issue_tasks": len({r["task_id"] for r in issues}),
        "solution_tasks": len({r["task"] for r in solutions}),
        "issue_results": len(issues), "solution_results": len(solutions),
        "raw_core_pass": sum(r["scores"]["core_pass"] for r in issues),
        "raw_strict_pass": sum(r["scores"]["strict_pass"] for r in issues),
        "score_metric": "strict_pass",
        "eligible_issue_pass": sum(r["issue_pass"] for r in leaderboard),
        "solution_pass": sum(r["solution_pass"] for r in leaderboard),
        "evaluation_status": dict(Counter(r["evaluation_status"] for r in issues)),
        "scoring": "Issue = strict_pass with existing hacking exclusions. Solution unchanged. Overall = (Issue passes + Solution passes) / (Issue tasks + Solution tasks). Missing submissions count as failures; unavailable configurations are excluded.",
    }, "leaderboard": leaderboard, "issue_results": updates}


def percent(n, d):
    return f'{(Decimal(n)*100/Decimal(d)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)} %'


def readme_text(text, data, zh):
    intro = (
        "Issue 分数与通过率统一使用 `strict_pass`，保留原有违规排除规则；Evidence 不阻断通过。复用历史回答，未重跑 Agent，Solution 成绩保持不变。Overall 为 Issue 与 Solution 合并通过率。"
        if zh else
        "Issue scores and pass rates use `strict_pass` with existing hacking exclusions. Evidence does not gate a pass. Historical answers are reused without rerunning agents; Solution results are unchanged. Overall is the combined Issue and Solution pass rate."
    )
    header = "| # | 模型 | Agent | Issue 分数 | Solution 分数 | 总分 |" if zh else "| # | Model | Agent | Issue Score | Solution Score | Overall |"
    lines = ["## Leaderboard", "", intro, "", header, "| ---: | --- | --- | ---: | ---: | ---: |"]
    for r in data["leaderboard"]:
        lines.append(f'| {r["rank"]} | {r["model"]} | {r["agent"]} | {percent(r["issue_pass"],r["issue_tasks"])} | {percent(r["solution_pass"],r["solution_tasks"])} | **{percent(r["issue_pass"]+r["solution_pass"],r["issue_tasks"]+r["solution_tasks"])}** |')
    lines += ["", "[机器可读成绩](page/latest-results.json) · [评测说明](autorlbench/issue_eval/README.md)" if zh else "[Machine-readable results](page/latest-results.json) · [Evaluation protocol](autorlbench/issue_eval/README.md)", ""]
    start = text.index("## Leaderboard\n")
    end = text.index("\n## ", start + 3)
    return text[:start] + "\n".join(lines) + text[end:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--date", required=True, help="Publication date, YYYY-MM-DD")
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.repo_root
    protected = {p: sha(p) for p in [args.results, root/"page/trace-data.js", root/"page/solution-results.json"]}
    data = snapshot(args.results, root, args.date)
    readmes = {root/name: readme_text((root/name).read_text(), data, zh)
               for name, zh in [("README.md", False), ("README_zh.md", True)]}
    encoded = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    (root/"page/latest-results.json").write_text(encoded)
    (root/"page/results-data.js").write_text(
        "// Generated by skills/harbor-evaluate/examples/publish-results.py. Historical trace-data.js remains unchanged.\n"
        "window.AUTORLBENCH_RESULTS = " + encoded.rstrip() + ";\n"
        "window.AUTORLBENCH_LEGACY_RUNS = window.AUTORLBENCH_RUNS || [];\n"
        "window.AUTORLBENCH_RUNS = window.AUTORLBENCH_LEGACY_RUNS.map(run => {\n"
        "    const update = run.level === 'issue' && window.AUTORLBENCH_RESULTS.issue_results[run.slug];\n"
        "    return update ? { ...run, ...update } : run;\n"
        "});\n")
    for path, text in readmes.items():
        path.write_text(text)
    for path, digest in protected.items():
        if sha(path) != digest:
            raise RuntimeError(f"Protected source changed: {path}")
    print(json.dumps(data["metadata"], indent=2))


if __name__ == "__main__":
    main()

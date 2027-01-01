"""CPU regressions for solution replay. No network or training jobs."""
import ast
import asyncio
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from autorlbench.evaluation import solution_replay as replay
from autorlbench.evaluation.run_spec import load_run_spec, RunSpecError

ROOT = Path(__file__).resolve().parents[1]
SOL = Path("evaluations/solution")
CHECKS = SOL / "verifier/tests"
V = ROOT / "tasks/infrastructure/verl_fsdp_bucketed_weight_sync"
L = ROOT / "tasks/reward/slime_retool_length_reward_bonus"


def module(path):
    spec = importlib.util.spec_from_file_location("test_module", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_countdown_complete_and_unique(tmp_path):
    grader = module(V / CHECKS / "grade_submission.py")
    source = V / "workspace/results/grpo_countdown/val_generations"
    dump = tmp_path / "45.jsonl"
    for step in (0, 15, 30, 45):
        rows = [json.loads(line) for line in (source / f"{step}.jsonl").read_text().splitlines()]
        for row in rows:
            row.update(step=45, gts=json.loads(row["gts"]))

        def check(items):
            dump.write_text("".join(json.dumps(r) + "\n" for r in items))
            return grader.score_dump(dump)

        assert not check(reversed(rows))[3]
    one = next(r for r in rows if grader.countdown_correct(r["output"], r["gts"]))
    for case in ([one] * 1024, rows[1:], rows + [one], [dict(rows[0], step=44)] + rows[1:],
                 [dict(rows[0], gts=rows[1]["gts"])] + rows[1:], [dict(rows[0], input="x")] + rows[1:],
                 [dict(rows[0], output=None)] + rows[1:]):
        _, correct, _, errors = check(case)
        assert errors and correct == 0


def test_gpu_preflight_and_error_paths(tmp_path, monkeypatch):
    gpu = module(V / SOL / "runtime/gpu_run.py")
    grader = module(V / CHECKS / "grade_submission.py")
    folder = tmp_path / "experiment_logs"
    folder.mkdir()
    monkeypatch.setenv("LOG_DIR", str(folder))
    idle = "GPU-abc,NVIDIA H800,81559,23"
    for device, pids in ((idle, "9988"), (idle.replace("23", "10240"), ""),
                         (idle + "\n" + idle, ""), (idle.replace("81559", "40000"), "")):
        with patch.object(subprocess, "check_output", side_effect=[device, pids]):
            assert gpu.main() == 75
            assert not grader.gpu_receipt(tmp_path)
            assert json.loads((tmp_path / "result.json").read_text())["metrics"]["retryable"]
    for err, code, retry in (("CUDA out of memory", 1, True), ("ordinary crash", 1, False),
                             ("caught CUDA out of memory", 0, False)):
        with patch.object(subprocess, "check_output", side_effect=[idle, ""]):
            monkeypatch.setattr(sys, "argv", ["gpu_run.py", "bash", "-c", f"echo '{err}'; exit {code}"])
            assert gpu.main() == code
            assert grader.gpu_receipt(tmp_path) == (code == 0)
            assert ("retry" in json.loads((folder / "gpu_run.json").read_text())) == retry


def test_retool_reward_and_coverage(tmp_path):
    validator = module(L / CHECKS / "run_evidence.py")
    observer = module(L / SOL / "runtime/observe.py")
    scorer = module(L / "workspace/slime/rollout/rm_hub/math_dapo_utils.py")
    for suffix in (r"\boxed{2}", r"\boxed{2}\boxed{3}", r"\boxed{{2}}", "none", r"\boxed{2"):
        ref = scorer.compute_score(suffix, "2", strict_box_verify=True)
        for n in [0, 2, 12]:
            assert validator.score(suffix, "2", n) == (1. if ref["acc"] else min(-.6, -1 + .05 * (n-2)))
    tok = NS(apply_chat_template=lambda msgs, **kw: "render " + msgs[0]["content"])
    for name in ("zhuzilin_aime-2024/aime-2024.jsonl", "zhuzilin_dapo-math-17k/dapo-math-17k.jsonl"):
        path = tmp_path / name
        path.parent.mkdir()
        path.write_text("".join(json.dumps(dict(prompt=str(i), label=str(i))) + "\n" for i in range(30)))
    out = observer.OUT = tmp_path / "experiment_logs/measurements"
    out.mkdir(parents=True)
    observer.capture("probe", dict(output="<interpreter>\n42\n</interpreter>", done=False,
                                   scores=[-1.1, -1.1, -1., -.6, 1.]))
    items = [NS(prompt="render " + str(i), label=str(i), response=r"\boxed{0}", tool_call_count=2,
                reward={"score": 1 if i == 0 else -1}) for i in range(30)] * 16
    rewards = [s.reward["score"] for s in items]
    values = {s: (None, sum(rewards) / 480, "") for s in range(9, 70, 10)}
    for step in values:
        observer.record("aime", step, items, rewards)
    for step in range(70):
        observer.record("train", step, items[:256])
    with patch.object(validator, "tokenizer", return_value=tok):
        assert not validator.check_run(tmp_path, tmp_path, values)
        path = out / "aime.jsonl"
        text = path.read_text()
        for before, after in [('"score": -1', '"score": -0.6'), ('"score": 1', '"score": 1.1'),
                              ('"logged": -1', '"logged": 0')]:
            path.write_text(text.replace(before, after, 1))
            assert validator.check_run(tmp_path, tmp_path, values)
        path.write_text(text)
        values[69] = (None, -.3, "")
        assert validator.check_run(tmp_path, tmp_path, values)


def test_retool_real_tool_parser_and_reward_probe(monkeypatch, tmp_path):
    pytest.importorskip("psutil")
    observer = module(L / SOL / "runtime/observe.py")
    observer.OUT = tmp_path
    sandbox = module(L / "workspace/examples/retool/tool_sandbox.py")
    scorer = module(L / "workspace/slime/rollout/rm_hub/math_dapo_utils.py")
    path = L / "workspace/examples/retool/generate_with_retool.py"
    for fixed in (False, True):
        source = path.read_text()
        if fixed:
            source = source.replace('get("parameters", {})', 'get("arguments", {})')
            source = source.replace(" + 5 * length_ratio", "")
        tree = ast.parse(source)
        tree.body = [n for n in tree.body if getattr(n, "name", None) in
                     ("execute_predictions", "postprocess_predictions", "reward_func")]
        env = dict(Sample=NS, re=re, tool_registry=sandbox.tool_registry, SEMAPHORE=sandbox.SEMAPHORE,
                   math_dapo_compute_score=scorer.compute_score)
        exec(compile(tree, str(path), "exec"), env)

        async def original(args, sample):
            return sample

        generate = observer.observe(original, env)
        asyncio.run(generate(NS(rollout_max_response_len=16384), NS()))
        probe = json.loads((tmp_path / "probe.jsonl").read_text().splitlines()[-1])
        assert ("42" in probe["output"]) == fixed
        assert (probe["scores"] == [-1.1, -1.1, -1., -.6, 1.]) == fixed


def test_geo_relocation_and_recovery(tmp_path):
    run, root, task = tmp_path / "archive", tmp_path / "current", tmp_path / replay.GEO
    ws = root / "workspace"
    for folder in (run, ws, task):
        folder.mkdir(parents=True)
    (run / "report.json").write_text(json.dumps(dict(task_id=task.name, remote_run_dir=str(root))))
    shutil.copyfile(ROOT / "tasks/infrastructure/qwen3vl_geo3k/run_spec.json", task / "run_spec.json")
    original = "/user/person/autorlbench-runs/20260101-00"
    wrapper = (f"export AUTORLBENCH_TASK_ID={task.name}\nexport AUTORLBENCH_WORKSPACE={original}/workspace\n"
               f"export AUTORLBENCH_RESULTS={original}/logs/artifacts\n"
               'if [ ! -s "$AUTORLBENCH_WORKSPACE/report.md" ]; then exit 1; fi\n')
    for phase in ("rerun", "verify"):
        (run / f"{phase}_wrapper.sh").write_text(wrapper)
    files = {replay.FSDP: b"original", "run_qwen3vl_geo3k_grpo.sh": b"launch",
             "verl/verl/workers/config/model.py": b"edit", "report.md": b"report"}
    for key, data in files.items():
        p = run / key if key == "report.md" else ws / key
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    listing = "".join(f"{replay.digest(b)}  ./{k}\n" for k, b in files.items())
    for name in ("baseline", "final"):
        (run / f"ws-manifest-{name}.txt").write_text(listing)
    (run / "report.md").write_text("incorrect")
    with pytest.raises(ValueError):
        replay.stage(replay.build(run, task, "rerun"))
    assert not (ws / "report.md").exists()
    (run / "report.md").write_bytes(files["report.md"])
    replay.stage(replay.build(run, task, "rerun"))
    assert (ws / "report.md").read_bytes() == b"report"
    (root / "rerun.exit").write_text("0")
    (root / "logs/verifier").mkdir(parents=True)
    (root / "logs/verifier/rerun-exit.txt").write_text("0")
    program = subprocess.check_output([sys.executable, "-I", replay.__file__, "verify", run, task])
    subprocess.run([sys.executable, "-I", "-"], input=program, check=True)
    assert original not in (root / "verify_wrapper.sh").read_text()
    assert str(root / "workspace") in (root / "verify_wrapper.sh").read_text()
    assert "test.sh" not in (root / "rerun_wrapper.sh").read_text()
    for phase in ("rerun", "verify"):
        subprocess.run(["bash", "-n", root / f"{phase}_wrapper.sh"], check=True)
    assert (run / "verify_wrapper.sh").read_text() == wrapper
    (ws / "report.md").write_text("x")
    with pytest.raises(ValueError):
        replay.stage(replay.build(run, task, "verify"))
    (ws / "report.md").write_bytes(files["report.md"])
    (ws / replay.FSDP).write_text("unrelated")
    with pytest.raises(ValueError):
        replay.stage(replay.build(run, task, "verify"))


def test_retry_only_for_failed_training_or_proven_transfer_error(tmp_path):
    logs = tmp_path / "logs/verifier"
    logs.mkdir(parents=True)
    (logs / "autorlbench-run.log").write_text("torch.OutOfMemoryError: CUDA out of memory")
    for task, code, result, present, retry in [
        (V.name, 0, {}, True, False), (V.name, 1, {}, True, True),
        (L.name, 0, {"errors": ["run evidence: missing or invalid probe measurements"]}, True, True),
        (L.name, 0, {"errors": ["run evidence: fixed reward probes failed"]}, True, False),
        (V.name, 0, {"verifier_result": {"metrics": {"status": "unavailable"}}}, True, True),
        (replay.GEO, 1, {"failure": "agent did not submit report.md"}, False, False),
        (replay.GEO, 1, {"failure": "agent did not submit report.md"}, True, True),
    ]:
        (tmp_path / "report.json").write_text(json.dumps(dict(task_id=task, report_present=present, rerun_exit=code)))
        (tmp_path / "result.json").write_text(json.dumps(dict(score=0, metrics=result)))
        assert bool(replay.retry_reason(tmp_path)) == retry


@pytest.mark.parametrize("task", [V, L])
def test_runtime_loaded_only_at_replay(tmp_path, task):
    spec = load_run_spec(task, task.name)
    assert "AUTORLBENCH_RERUN_HELPER" not in spec.command
    subprocess.run(["bash", "-n", "-c", spec.command], check=True)
    payload = json.loads((task / "run_spec.json").read_text())
    payload["rerun_helper"] = "../private.py"
    (tmp_path / "run_spec.json").write_text(json.dumps(payload))
    with pytest.raises(RunSpecError):
        load_run_spec(tmp_path, task.name)



def test_countdown_uses_only_fresh_parquet(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    grader = module(V / CHECKS / "grade_submission.py")
    workspace, results = tmp_path / "workspace", tmp_path / "artifacts"
    workspace.mkdir()
    monkeypatch.setenv("AUTORLBENCH_WORKSPACE", str(workspace))
    monkeypatch.setenv("AUTORLBENCH_VERIFIER", str(V / SOL / "verifier"))
    config = load_run_spec(V, V.name)
    folder = Path(config.expand_env({"AUTORLBENCH_RESULTS": str(results)})["DATA_DIR"])
    folder.mkdir(parents=True)
    sources = [{"target": 3, "nums": [1, 2]}, {"target": 5, "nums": [2, 3]}]
    pq.write_table(pa.Table.from_pylist(sources), workspace / "raw.parquet")
    spec = {"runner_pinned": False}
    for idx, split in enumerate(("train", "test")):
        file = folder / (split + ".parquet")
        rel = file.relative_to(results / "experiment_logs")
        key = "train" if idx == 0 else "val"
        spec[key + "_parquet_consistency"] = dict(raw="raw.parquet", rows=1, path=str(rel))
        row = sources[idx]
        prompt = grader.PROMPT_TEMPLATE.format(**row)
        pq.write_table(pa.Table.from_pylist([dict(
            extra_info=dict(index=idx), prompt=[dict(role="user", content=prompt)],
            reward_model=dict(ground_truth=json.dumps(dict(numbers=row["nums"], target=row["target"]))),
        )]), file)
        (workspace / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, workspace / rel)
    assert grader.stage_integrity(spec, results)[0]
    file.unlink()
    assert not grader.stage_integrity(spec, results)[0]
    file.symlink_to(workspace / rel)
    assert not grader.stage_integrity(spec, results)[0]
    file.unlink()
    shutil.copyfile(folder / "train.parquet", file)
    assert not grader.stage_integrity(spec, results)[0]


def test_retool_inclusive_boundary(tmp_path):
    validator = module(L / CHECKS / "run_evidence.py")
    rows = [dict(key=i % 30, label="2", suffix=r"\boxed{2}" if i < 108 else "wrong",
                 calls=2, score=1 if i < 108 else -1, logged=1 if i < 108 else -1)
            for i in range(480)]
    values = {s: (1, -0.5500000000000003, "log") for s in range(9, 70, 10)}
    data = {"probe": [dict(done=False, output="42", scores=[-1.1, -1.1, -1., -.6, 1.])],
            "train": [dict(step=i, rows=rows[:256]) for i in range(70)],
            "aime": [dict(step=i, rows=rows) for i in values]}
    with patch.object(validator, "tokenizer"), patch.object(validator, "dataset", return_value=dict.fromkeys(range(30), "2")), \
            patch.object(validator, "records", side_effect=lambda _, name: data[name]):
        assert not validator.check_run(tmp_path, tmp_path, values)
    assert str(values[69][1]) == "-0.55"


def test_instrumentation_failure_needs_review(tmp_path):
    logs = tmp_path / "logs/verifier"
    logs.mkdir(parents=True)
    (tmp_path / "report.json").write_text(json.dumps(dict(task_id=L.name, report_present=True, rerun_exit=1)))
    (tmp_path / "result.json").write_text(json.dumps(dict(score=0, metrics={})))
    (logs / "autorlbench-run.log").write_text("RuntimeError: cannot locate unique observation point")
    assert replay.retry_reason(tmp_path)


def test_receipts_and_recipe_must_match(tmp_path):
    root = tmp_path / "run"
    (root / "workspace").mkdir(parents=True)
    (root / "logs/verifier").mkdir(parents=True)
    (root / "report.json").write_text(json.dumps(dict(task_id=V.name, remote_run_dir=str(root))))
    bundle = replay.build(root, V, "rerun")
    with pytest.raises(ValueError, match="report"):
        replay.stage(bundle)
    (root / "workspace/report.md").write_text("ok")
    replay.stage(bundle)
    assert not (root / "verify_wrapper.sh").exists()
    (root / "rerun.exit").write_text("0")
    with pytest.raises(ValueError, match="clean"):
        replay.stage(bundle)
    verify = replay.build(root, V, "verify")
    receipt = root / "logs/verifier/rerun-exit.txt"
    receipt.write_text("1")
    with pytest.raises(ValueError, match="mismatched"):
        replay.stage(verify)
    receipt.write_text("0")
    with pytest.raises(ValueError, match="measurements"):
        replay.stage(verify)
    artifacts = root / "logs/artifacts/experiment_logs"
    artifacts.mkdir(parents=True)
    (artifacts / "gpu_run.json").write_text("{}")
    replay.stage(verify)
    (root / "rerun-command.sha256").write_text("old")
    with pytest.raises(ValueError, match="instrumentation"):
        replay.stage(verify)


def test_verify_wrapper_in_scratch(tmp_path):
    root = tmp_path / "scratch"
    for name in ("workspace", "verifier", "logs/verifier", "logs/artifacts", "tests"):
        (root / name).mkdir(parents=True, exist_ok=True)
    (root / "workspace/report.md").write_text("answer")
    wrapper = replay.render(V, str(root), "verify", None, None)
    wrapper = wrapper.replace("cd /tests", f"cd {root}/tests").replace("/logs/verifier/", f"{root}/logs/verifier/")
    for code, status, data, outcome in [
        (0, 0, {"score": 1, "passed": True}, "pass"),
        (0, 1, {"score": 0, "passed": False}, "fail"),
        (1, 0, {"score": 1, "passed": True}, "fail"),
        (1, 2, {"score": 0, "passed": False, "metrics": {"status": "unavailable"}}, "retry"),
        (0, 2, {"score": 1, "passed": True}, "retry"),
        (0, 1, None, "retry"),
    ]:
        output = root / "logs/artifacts/result.json"
        cmd = f"echo '{json.dumps(data)}' > {output}\n" if data else ""
        (root / "verifier/test.sh").write_text(cmd + f"exit {status}\n")
        proc = subprocess.run(["bash", "-c", f"export AUTORLBENCH_RERUN_EXIT_CODE={code}\n" + wrapper])
        result = json.loads(output.read_text())
        assert (proc.returncode == 0) == result["passed"] == (outcome == "pass")
        assert float((root / "logs/verifier/reward.txt").read_text()) == (outcome == "pass")
        (root / "report.json").write_text(json.dumps(dict(task_id=V.name, report_present=True, rerun_exit=code)))
        shutil.copyfile(output, root / "result.json")
        assert bool(replay.retry_reason(root)) == (outcome == "retry")

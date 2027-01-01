"""Bind two-stage solution replay to the selected run, never to a previous clone.

The staging client emits a standalone, offline Python program for the shared
run directory. It carries no verifier, oracle, dataset or model. Rebinding an
old wrapper does not edit the archived submission or its original wrappers.
"""
from __future__ import annotations

import base64
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile

GEO = "qwen3vl_geo3k"
FSDP = "verl/verl/utils/fsdp_utils.py"
LEGACY = "702d5babfb531279af323489b4b5c85b456ffa1e06c6739458f1ad1a3f690f0b"
SOURCE_SUFFIXES = {".py", ".sh", ".yaml", ".yml", ".toml", ".jinja", ".jinja2"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(path):
    entries = {}
    for line in path.read_text().splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  \./(.+)", line)
        if match:
            key = match[2]
            if key in entries or key.startswith("/") or ".." in Path(key).parts:
                raise ValueError(f"invalid manifest entry: {key}")
            entries[key] = match[1]
    return entries


def geo_inputs(run, task, bundle):
    final = manifest(run / "ws-manifest-final.txt")
    baseline = manifest(run / "ws-manifest-baseline.txt")
    expected = final.get("report.md")
    if not expected:
        raise ValueError("missing final report entry: do not infer an answer from another run")
    if expected == digest(b""):
        raise ValueError("empty original submission, no replay required")
    for path in (run / "report.md", run / "logs/artifacts/report.md"):
        if path.is_file() and not path.is_symlink() and digest(path.read_bytes()) == expected:
            bundle["report"] = base64.b64encode(path.read_bytes()).decode()
            break
    bundle["expected"] = expected
    # Some large listings were cut off mid-stream. Only accept independently
    # recovered hashes for absent entries, never replace a recorded digest.
    if recovered := os.environ.get("AUTORLBENCH_RECOVERED_MANIFEST"):
        for name, value in manifest(Path(recovered)).items():
            if name in final and final[name] != value:
                raise ValueError(f"recovered manifest conflicts with final: {name}")
            final[name] = value
    changed = run / "workspace_changed.txt"
    if changed.exists():
        for entry in changed.read_text().splitlines():
            name = entry.removeprefix("/workspace/")
            if Path(name).suffix in SOURCE_SUFFIXES and name not in final:
                raise ValueError(f"unconfirmed source change: {name}. Supply a trace-verified digest")
    files = {p: sha for p, sha in final.items() if Path(p).suffix in SOURCE_SUFFIXES}
    if FSDP not in files or "run_qwen3vl_geo3k_grpo.sh" not in files or not baseline:
        raise ValueError("incomplete Geo3K workspace inventory")
    if files[FSDP] == baseline.get(FSDP) == LEGACY:
        fixed = (task / "workspace" / FSDP).read_bytes()
        bundle["compat"] = base64.b64encode(fixed).decode()
        files[FSDP] = digest(fixed)
    # Detect missing/new edits without treating a truncated tail as deletions.
    if "verl/verl/workers/config/model.py" not in files:
        raise ValueError("no final or recovered model.py digest")
    bundle["files"] = files


def render(task, root, phase, spec, expected):
    """Generate both phases from current settings, including for one-stage archives."""
    env = {
        "AUTORLBENCH_EVALUATION_LEVEL": "solution", "AUTORLBENCH_TASK_ID": task.name,
        "AUTORLBENCH_WORKSPACE": "/workspace", "AUTORLBENCH_RESULTS": "/logs/artifacts",
        "AUTORLBENCH_VISIBLE_TASK": "/autorlbench", "AUTORLBENCH_PREPARED": "/autorlbench/prepared",
        "AUTORLBENCH_MODELS": "/autorlbench/models", "AUTORLBENCH_DATASETS": "/autorlbench/datasets",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "WANDB_MODE": "offline", "WANDB_API_KEY": "autorlbench-offline", "WANDB_SILENT": "true",
    }
    if expected:
        env["AUTORLBENCH_REPORT_SHA256"] = expected
    if phase == "verify":
        env.update(AUTORLBENCH_WORKSPACE=root + "/workspace", AUTORLBENCH_RESULTS=root + "/logs/artifacts",
                   AUTORLBENCH_VERIFIER=root + "/verifier", AUTORLBENCH_ORACLE="/tests/oracle",
                   AUTORLBENCH_STAGE="verifier", AUTORLBENCH_TASK_ROOT="/tests")
    else:
        env.update(AUTORLBENCH_STAGE="rerun", PYTHONUNBUFFERED="1", PYTHONUSERBASE="/workspace/.autorlbench-user")
        env.update(spec.expand_env(env))
    header = "#!/usr/bin/env bash\nset -eo pipefail\n"
    header += "".join(f"export {k}={shlex.quote(v)}\n" for k, v in env.items())
    if phase == "rerun":
        return header + """
cd /workspace
if [ -f /autorlbench/prepared/autorlbench-activate.sh ]; then
    . /autorlbench/prepared/autorlbench-activate.sh
fi
export PYTHONPATH=/workspace:${PYTHONPATH:-}
if [ ! -s report.md ] || [ -L report.md ]; then
    echo 1 > /logs/verifier/rerun-exit.txt
    exit 1
fi
cp report.md /logs/artifacts/report.md
set +e
timeout """ + str(spec.timeout_s) + "s bash -c " + shlex.quote(spec.command) + """ 2>&1 | tee /logs/verifier/autorlbench-run.log
code=${PIPESTATUS[0]}
echo "$code" > /logs/verifier/rerun-exit.txt
exit "$code"
"""
    return header + r"""
cd /tests
unset BASH_ENV ENV PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1
: "${AUTORLBENCH_RERUN_EXIT_CODE:?}"
rm -f "$AUTORLBENCH_RESULTS/result.json" /logs/verifier/reward.txt /logs/verifier/autorlbench-result.json
status=0
if [ -s "$AUTORLBENCH_WORKSPACE/report.md" ] && [ ! -L "$AUTORLBENCH_WORKSPACE/report.md" ]; then
    bash "$AUTORLBENCH_VERIFIER/test.sh" || status=$?
else
    echo '{"passed":false,"score":0,"metrics":{"failure":"agent did not submit report.md"}}' > "$AUTORLBENCH_RESULTS/result.json"
    status=1
fi
python3 -I - "$AUTORLBENCH_RESULTS/result.json" "$AUTORLBENCH_RERUN_EXIT_CODE" "$status" <<'PY_RESULT'
import json, math, sys
from pathlib import Path
path = Path(sys.argv[1])
code, status = map(int, sys.argv[2:])
try:
    result = json.loads(path.read_text())
    score = result["score"]
    if type(score) not in (int, float) or not 0 <= score <= 1 or not math.isfinite(score):
        raise ValueError
    if type(result.get("passed")) is not bool or (status and result["passed"]):
        raise ValueError
except (OSError, KeyError, ValueError, TypeError):
    result = dict(score=0, passed=False, metrics=dict(status="unavailable", infrastructure_errors=["invalid verifier output"]))
if code:
    result = dict(score=0, passed=False, metrics=dict(failure="system rerun failed", rerun_exit_code=code, verifier_result=result))
path.write_text(json.dumps(result) + "\n")
Path("/logs/verifier/autorlbench-result.json").write_bytes(path.read_bytes())
Path("/logs/verifier/reward.txt").write_text(str(result["score"] if result["passed"] else 0) + "\n")
sys.exit(0 if result["passed"] else 1)
PY_RESULT
"""


def build(run, task, phase):
    report = json.loads((run / "report.json").read_text())
    root = report["remote_run_dir"]
    if (report["task_id"] != task.name or not re.fullmatch(r"/[\w./-]+", root)
            or ".." in Path(root).parts or root == "/"):
        raise ValueError("task or remote run mismatch")
    bundle = dict(root=root, phase=phase)
    if __package__:
        from .run_spec import load_run_spec
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from run_spec import load_run_spec
    spec = load_run_spec(task, task.name)
    if not spec or not spec.timeout_s:
        raise ValueError("missing replay recipe")
    if task.name == GEO:
        geo_inputs(run, task, bundle)
    else:
        root_spec = task / "run_spec.json"
        payload = {}
        if root_spec.is_file():
            payload = json.loads(root_spec.read_text())
        if "rerun_helper" in payload:
            name = payload["rerun_helper"]
            recipe = json.dumps([spec.command, spec.env, spec.timeout_s, spec.log_roots], sort_keys=True)
            bundle["runtime"] = [name, digest(recipe.encode())]
    bundle["wrapper"] = render(task, root, phase, spec, bundle.get("expected"))
    return bundle


def stage(bundle):
    root = Path(bundle["root"]).resolve(strict=True)
    workspace = root / "workspace"
    phase = bundle["phase"]

    def checked(path):
        if path.resolve() != path or not path.is_relative_to(root):
            raise ValueError(f"unexpected symlink or path: {path}")
        return path

    def install(path, data):
        checked(path)
        if path.is_file() and path.read_bytes() == data:
            return
        # A reconstructed workspace can be a hardlink clone of a shared base.
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            f.write(data)
        os.chmod(f.name, 0o644)
        os.replace(f.name, path)

    if phase not in {"rerun", "verify"}:
        raise ValueError("unknown replay phase")
    if not checked(workspace).is_dir():
        raise ValueError("missing replay workspace")
    if phase == "rerun" and any((root / p).exists() for p in ("verifier", "oracle", "oracle.md", "verify_wrapper.sh", "rerun.exit")):
        raise ValueError("fresh rerun requires a clean training-only run directory")
    if phase == "verify":
        receipt = checked(root / "rerun.exit")
        worker = checked(root / "logs/verifier/rerun-exit.txt")
        if not receipt.is_file() or not worker.is_file():
            raise ValueError("isolated rerun receipt missing")
        code = receipt.read_text().strip()
        if not code.isdigit() or not 0 <= int(code) <= 255 or worker.read_text().strip() != code:
            raise ValueError("invalid or mismatched rerun receipts")
    if "expected" in bundle:
        migrate = False
        for name, expected in bundle["files"].items():
            actual = digest(checked(workspace / name).read_bytes())
            if name == FSDP and actual == LEGACY and "compat" in bundle and phase == "rerun":
                migrate = True
            elif actual != expected:
                raise ValueError(f"reconstructed source differs from manifest: {name}")
        path = checked(workspace / "report.md")
        if path.exists():
            if digest(path.read_bytes()) != bundle["expected"]:
                raise ValueError("report differs from original submission")
        else:
            data = base64.b64decode(bundle.get("report", ""))
            if not data or digest(data) != bundle["expected"]:
                raise ValueError("original report unavailable")
            install(path, data)
        if migrate:
            install(workspace / FSDP, base64.b64decode(bundle["compat"]))
    else:
        report = checked(workspace / "report.md")
        if not report.is_file() or not report.stat().st_size:
            raise ValueError("missing replay report; restore the original submission first")
        if "runtime" in bundle:
            name, data = bundle["runtime"]
            runtime = checked(root / "rerun-command.sha256")
            if phase == "rerun":
                install(runtime, data.encode())
            elif not runtime.is_file() or runtime.read_text() != data:
                raise ValueError("old rerun lacks current instrumentation; use a fresh phase 1")
            elif code == "0":
                kind = "gpu_run.json" if name == "gpu_run.py" else "measurements"
                if not checked(root / "logs/artifacts/experiment_logs" / kind).exists():
                    raise ValueError("missing fresh measurements; use a fresh phase 1")
    install(root / f"{phase}_wrapper.sh", bundle["wrapper"].encode())


def retry_reason(run):
    report = json.loads((run / "report.json").read_text())
    name = report["task_id"]
    if report.get("report_present") is False and not (run / "result.json").is_file():
        return ""
    try:
        result = json.loads((run / "result.json").read_text())
    except (OSError, ValueError):
        return "missing structured verifier result"
    if not isinstance(result, dict) or type(result.get("score")) not in (float, int) or not 0 <= result["score"] <= 1:
        return "invalid structured verifier score"
    try:
        code = int((run / "logs/verifier/rerun-exit.txt").read_text())
    except (OSError, ValueError):
        code = report.get("rerun_exit")
    while isinstance(result, dict):
        metrics = result.get("metrics") or {}
        if metrics.get("status") == "unavailable" or metrics.get("infrastructure_errors"):
            return str(metrics.get("infrastructure_errors") or "verification unavailable")
        if ("did not submit report.md" in str(metrics.get("failure"))
                and (report.get("report_present") or code == 0)):
            return "report transfer failed"
        if metrics.get("rerun_exit_code") is not None:
            code = metrics["rerun_exit_code"]
        result = metrics.get("verifier_result")
    if name.startswith("slime_") and code in (0, "0"):
        # Missing hooks can also mean a launcher imported a different source tree.
        # Preserve evidence for review instead of crediting an unobserved run.
        if any("missing or invalid " in str(e) and " measurements" in str(e)
               for e in metrics.get("errors", [])):
            return "missing training measurements; check instrumentation before scoring"
    if code not in (0, "0", None):
        path = run / "logs/verifier/autorlbench-run.log"
        if path.is_file():
            with path.open("rb") as f:
                for line in f:
                    if name.startswith("slime_") and (b"cannot locate unique observation point" in line
                            or b"No module named 'slime._measure_run'" in line):
                        return "measurement hook not installed; review the submission before replay"
                    if name == GEO and b"_is_hf_initialized" in line and b"TypeError" in line:
                        return "incompatible FSDP initialization"
                    if name == "slime_retool_length_reward_bonus" and b"No module named 'slime.utils.logging_utils'" in line:
                        return "converter import failure"
                    if name.startswith("verl_") and re.search(
                            rb"torch\.(?:cuda\.)?OutOfMemoryError|CUDA out of memory|CUDA_ERROR_OUT_OF_MEMORY|GPU preflight:", line):
                        return "GPU failure; retry on the same idle device class"
    return ""


if __name__ == "__main__":
    phase, run, *args = sys.argv[1:]
    if phase == "retry":
        print(retry_reason(Path(run)))
    elif phase in {"rerun", "verify"}:
        bundle = build(Path(run), Path(args[0]), phase)
        print("import base64, hashlib, os, tempfile\nfrom pathlib import Path")
        print(f"FSDP = {FSDP!r}\nLEGACY = {LEGACY!r}")
        print(inspect.getsource(digest), inspect.getsource(stage), sep="\n")
        print(f"stage({bundle!r})")
    else:
        raise SystemExit("expected rerun, verify or retry")


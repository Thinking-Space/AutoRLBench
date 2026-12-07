"""Synthetic CPU-only receipt/launch-gate tests; NOT real-guest approvals."""
from __future__ import annotations

import base64
import copy
import datetime as dt
import hashlib
import http.server
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import yaml

from slime_bridge import launch_gui_guard as g


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def case(tmp_path):
    root = tmp_path / "synthetic-source"
    files = {}
    for rel in sorted(g.CORE_FILES):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("SYNTHETIC TEST SOURCE " + rel)
        files[rel] = sha(p.read_bytes())
    installation={"canonical_gui_source_sha256":files[g.GUEST], "gui_units_sha256":"b"*64, "expected_after_sha256":"c"*64}
    put(root / g.INSTALL, installation)
    files[g.INSTALL]=sha((root/g.INSTALL).read_bytes())
    put(root / g.MANIFEST, {"schema_version": 2, "files": files, "guest_composed_sha256":"c"*64, "deployed_cpu_files":files})
    manifest_sha = sha((root / g.MANIFEST).read_bytes())
    config = {
        "polar_rollout_url": "http://synthetic.invalid:18082",
        "polar_task_template": {
            "runtime": {"import_path": "slime_cua.polar.osworld_runtime:OSWorldRuntime", "kwargs": {}},
            "agent": {"import_path": "slime_cua.polar.osworld_harness:OSWorldHarness", "settings": {}},
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    raw = tmp_path / "SYNTHETIC-NOT-FOR-DEPLOYMENT.txt"
    raw.write_text("UNIT FIXTURE: no real guest or live fleet was operated")
    now = dt.datetime(2026, 9, 13, 20, 0, tzinfo=dt.timezone.utc)
    # These fields model an operator's trusted receipt. The fake source/fleet and
    # isolated directory must never be confused with actual deployment evidence.
    proof = {
        "schema_version": 1, "kind": "osworld_gui_real_guest_validation", "real_guest": True,
        "source_manifest_sha256": manifest_sha, "guest_server_sha256": "c"*64, "canonical_guest_server_sha256":files[g.GUEST], "gui_units_sha256":"b"*64,
        "guest_route": "/execute/gui", "gui_action_contract": 1,
        "deployment_fingerprint": "a" * 64, "checks": {key: True for key in g.CHECKS},
        "evidence_files": [{"path": raw.name, "sha256": sha(raw.read_bytes())}],
        "validated_at_utc": now.isoformat(), "fleet_observed_at_utc": now.isoformat(),
        "rollout_url": config["polar_rollout_url"],
        "nodes": [{"node_id": "synthetic-node", "gateway_url": "http://synthetic.invalid:8100", "deployment_fingerprint": "a" * 64,
                   "source_manifest_sha256": manifest_sha, "guest_server_sha256": "c"*64, "canonical_guest_server_sha256":files[g.GUEST], "gui_units_sha256":"b"*64,
                   "installed_pair_verified": True, "fresh_guest_startup_verified":True, "deployed_cpu_files": files}],
    }
    validation = tmp_path / "SYNTHETIC-approval.json"
    put(validation, proof)
    status = {"pipeline": {"pending_sessions": 0}, "nodes": {"nodes": [{
        "node_id": "synthetic-node", "gateway_url": "http://synthetic.invalid:8100", "healthy": True, "draining": False,
        "dispatch_reservations": 0, "metrics": {key: 0 for key in g.STAGES},
    }]}}
    return SimpleNamespace(root=root, path=path, config=config, proof=proof, validation=validation,
                           now=now, status=status, evidence=raw)


def approve(c, **kwargs):
    return g.approve(c.path, c.validation, root=c.root, now=c.now,
                     status_reader=lambda _: c.status, **kwargs)


def test_approval_pins_sources_yaml_receipt_and_effective_args(case):
    first = approve(case, request=30)
    assert first["gui_action_timeout_seconds"] == 30
    assert first["validated_node_ids"] == ["synthetic-node"]
    assert json.loads(base64.urlsafe_b64decode(first["pin"]))["validation_path"] == str(case.validation)
    second = approve(case, expected_pin=first["pin"], trainer_args=["--custom-config-path", str(case.path)],
                     runtime_env_json=json.dumps({"env_vars": {g.PIN_ENV: first["pin"]}}))
    assert first == second


@pytest.mark.parametrize("damage", ["source", "yaml", "raw-evidence", "receipt", "pin", "argv", "runtime-pin"])
def test_final_check_rejects_drift_and_does_not_submit(case, damage):
    first = approve(case)
    kw = {"expected_pin": first["pin"]}
    if damage == "source":
        (case.root / g.GUEST).write_text("OLD GUEST")
    elif damage == "yaml":
        case.path.write_text(case.path.read_text() + "# changed\n")
    elif damage == "raw-evidence":
        case.evidence.write_text("changed")
    elif damage == "receipt":
        case.proof["validated_at_utc"] = (case.now - dt.timedelta(seconds=1)).isoformat()
        put(case.validation, case.proof)
    elif damage == "pin":
        kw["expected_pin"] = "wrong"
    elif damage == "argv":
        kw["trainer_args"] = ["--custom-config-path", str(case.path), "--custom-config-path", str(case.path)]
    else:
        kw["runtime_env_json"] = '{"env_vars":{}}'
    with pytest.raises(ValueError):
        approve(case, **kw)


@pytest.mark.parametrize("key,value", [
    ("real_guest", False), ("real_guest", "true"), ("kind", "cpu_candidate"),
    ("schema_version", True), ("guest_server_sha256", "0" * 64),
    ("guest_route", "/execute"), ("gui_action_contract", True),
    ("checks", {}), ("evidence_files", []), ("nodes", []),
    ("source_manifest_sha256", "0" * 64), ("deployment_fingerprint", "unversioned"),
    ("rollout_url", "http://another-fleet"),
])
def test_no_missing_cpu_only_or_wrong_release_approval(case, key, value):
    case.proof[key] = value
    put(case.validation, case.proof)
    with pytest.raises(ValueError):
        approve(case)


@pytest.mark.parametrize("key", sorted(g.CHECKS))
def test_each_actual_guest_check_is_mandatory(case, key):
    case.proof["checks"][key] = "PASS"  # No truthiness acceptance.
    put(case.validation, case.proof)
    with pytest.raises(ValueError, match="actual guest"):
        approve(case)


@pytest.mark.parametrize("age", [1801, -31])
def test_stale_or_future_fleet_evidence_refused(case, age):
    case.proof["fleet_observed_at_utc"] = (case.now - dt.timedelta(seconds=age)).isoformat()
    put(case.validation, case.proof)
    with pytest.raises(ValueError, match="fresh installed"):
        approve(case)


@pytest.mark.parametrize("damage", ["new-node", "gateway", "unhealthy", "busy", "missing-metrics", "mixed-pair", "duplicate", "reserved", "pending-bool"])
def test_current_fleet_must_equal_idle_validated_pair(case, damage):
    node = case.status["nodes"]["nodes"][0]
    if damage == "new-node": node["node_id"] = "another-node"
    elif damage == "gateway": node["gateway_url"] = "http://new-host:8100"
    elif damage == "unhealthy": node["healthy"] = False
    elif damage == "busy": node["metrics"]["run_inflight"] = 1
    elif damage == "missing-metrics": node["metrics"] = {}
    elif damage == "reserved": node["dispatch_reservations"] = 1
    elif damage == "pending-bool": case.status["pipeline"]["pending_sessions"] = False
    elif damage == "mixed-pair": case.proof["nodes"][0]["guest_server_sha256"] = "old"
    else: case.proof["nodes"] *= 2
    put(case.validation, case.proof)
    with pytest.raises(ValueError): approve(case)


@pytest.mark.parametrize("bad", [False, True, 0, -1, 121, "nan", "inf", 10 ** 500, {}, []])
def test_invalid_timeout_refused_before_live_status(case, bad):
    case.config["polar_task_template"]["agent"]["settings"]["gui_action_timeout_seconds"] = bad
    case.path.write_text(yaml.safe_dump(case.config))
    with pytest.raises(ValueError): approve(case)


def test_override_precedence_placeholders_and_explicit_request(case):
    case.config["polar_task_template"]["runtime"]["kwargs"]["gui_action_timeout_seconds"] = 30
    case.config["polar_task_template"]["agent"]["settings"]["gui_action_timeout_seconds"] = "{args.polar_gui_timeout}"
    case.config["polar_gui_timeout"] = 60
    case.path.write_text(yaml.safe_dump(case.config))
    assert approve(case, request=60)["gui_action_timeout_seconds"] == 60
    with pytest.raises(ValueError, match="requested GUI"):
        approve(case, request=30)


def test_old_custom_template_cannot_silently_drop_explicit_timeout(case):
    with pytest.raises(ValueError, match="requested GUI"):
        approve(case, request=60)


@pytest.mark.parametrize("name", ["osworld_slime_grpo.yaml", "osworld_mage_hybrid_slime_grpo.yaml",
                                   "osworld_scalecua_mage_hybrid_slime_grpo.yaml"])
@pytest.mark.parametrize("timeout", [30, 60])
def test_all_default_template_timeout_fields_are_effective(name, timeout):
    import re
    source = (g.ROOT / "configs/polar" / name).read_text()
    assert source.count("gui_action_timeout_seconds: ${OSWORLD_GUI_ACTION_TIMEOUT_SECONDS}") == 2
    rendered = re.sub(r"\$\{([^}]+)\}", lambda m: str(timeout) if m[1] == "OSWORLD_GUI_ACTION_TIMEOUT_SECONDS" else "0", source)
    assert g.effective_timeout(yaml.safe_load(rendered)) == timeout


def test_runtime_args_cannot_bypass_approval_or_change_effective_value(case, monkeypatch):
    args = SimpleNamespace(custom_config_path=str(case.path), **case.config)
    monkeypatch.delenv(g.PIN_ENV, raising=False)
    with pytest.raises(ValueError, match="missing mandatory"):
        g.validate_runtime_args(args)
    pin = approve(case)["pin"]
    monkeypatch.setenv(g.PIN_ENV, pin)
    real_approve = g.approve
    monkeypatch.setattr(g, "approve", lambda *a, **kw: real_approve(*a, **kw, root=case.root,
        now=case.now, status_reader=lambda _: case.status))
    g.validate_runtime_args(args)
    args.polar_task_template["agent"]["settings"]["gui_action_timeout_seconds"] = 60
    with pytest.raises(ValueError, match="final parsed GUI"):
        g.validate_runtime_args(args)


def test_real_cli_missing_approval_fails_without_ray_or_guest(case):
    # Actual current source lock, invalid/missing approval: fails before network.
    command = [sys.executable, "-m", "slime_bridge.launch_gui_guard", "prepare", "--config", str(case.path)]
    proc = subprocess.run(command, text=True, capture_output=True, timeout=20,
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
    assert proc.returncode == 2 and "actual guest validation receipt required" in proc.stderr


def test_launcher_and_direct_entrypoint_wire_mandatory_gate():
    launcher = (g.ROOT / "scripts/polar/run_osworld_slime_grpo.sh").read_text()
    assert launcher.index("_polar_gui_release_guard prepare") < launcher.index('"${RAY_BIN}" start')
    assert launcher.index("_polar_gui_release_guard check") < launcher.index('"${RAY_BIN}" job submit')
    assert g.PIN_ENV in launcher and "gui-release-pre-submit.json" in launcher
    main = (g.ROOT / "src/slime_cua/polar/ov2_slime.py").read_text().split("def main()", 1)[1]
    assert main.index("validate_runtime_args(args)") < main.index("train = _get_ov2_train_function")


def test_no_guest_source_can_be_omitted_from_lock(case):
    manifest = json.loads((case.root / g.MANIFEST).read_text())
    manifest["files"].pop(g.GUEST)
    put(case.root / g.MANIFEST, manifest)
    with pytest.raises(ValueError, match="incomplete paired"):
        approve(case)


@pytest.mark.parametrize("damage", [False, True])
def test_actual_combined_submit_tail_with_synthetic_fleet_and_fake_ray(case, damage):
    from slime_bridge.launch_scope_guard import approve_config, EXPECTED_FORMAT_SCOPE_ENV

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_GET(self):
            assert self.path == "/rollout/status"
            body = json.dumps(case.status).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=.01), daemon=True)
    thread.start()
    try:
        # Only the local status API and a file-writing Ray stub run. Nothing
        # creates a guest or actor; the modeled approval is explicitly synthetic.
        manifest, digest = g.verify_sources()
        case.config["polar_rollout_url"] = f"http://127.0.0.1:{server.server_port}"
        case.path.write_text(yaml.safe_dump(case.config))
        case.proof.update(source_manifest_sha256=digest,
                          canonical_guest_server_sha256=manifest["files"][g.GUEST],
                          guest_server_sha256=manifest["guest_composed_sha256"],
                          gui_units_sha256=manifest["_installation"]["gui_units_sha256"],
                          rollout_url=case.config["polar_rollout_url"],
                          validated_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                          fleet_observed_at_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        case.proof["nodes"][0].update(source_manifest_sha256=digest,
                                     canonical_guest_server_sha256=manifest["files"][g.GUEST],
                                     guest_server_sha256=manifest["guest_composed_sha256"],
                                     gui_units_sha256=manifest["_installation"]["gui_units_sha256"],
                                     deployed_cpu_files=manifest["deployed_cpu_files"])
        put(case.validation, case.proof)
        gui = g.approve(case.path, case.validation)
        scope = approve_config(case.path)
        if damage:
            case.proof["checks"]["guest_timeout"] = False
            put(case.validation, case.proof)
        launcher = (g.ROOT / "scripts/polar/run_osworld_slime_grpo.sh").read_text()
        functions = []
        for name in ("_polar_format_scope_guard", "_polar_gui_release_guard"):
            functions.append(launcher[launcher.index(name + "() {"):].split("\n}\n", 1)[0] + "\n}")
        tail = launcher[launcher.index("# Validate the actual config path in the exact argv"):]
        marker = case.path.parent / "FAKE-RAY-CALLED"
        ray = case.path.parent / "fake-ray"
        ray.write_text(f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(marker)!r}).write_text('no actual Ray')\n")
        ray.chmod(0o700)
        env = {**os.environ, "PROJECT_ROOT": str(g.ROOT), "PYTHON_BIN": sys.executable,
               "CUSTOM_CONFIG_PATH": str(case.path), "RUN_ROOT": str(case.path.parent),
               "RAY_BIN": str(ray), "RAY_DASHBOARD_ADDRESS": "http://NOT-USED",
               "_POLAR_FORMAT_SCOPE_REQUEST": "", "_OSWORLD_GUI_TIMEOUT_REQUEST": "",
               "_APPROVED_FORMAT_SCOPE": scope["approved_scope"],
               "_APPROVED_FORMAT_CONFIG_SHA": scope["config_sha256"],
               "_GUI_EXECUTION_VALIDATION": str(case.validation), "_APPROVED_GUI_PIN": gui["pin"],
               "RUNTIME_ENV_JSON": json.dumps({"env_vars": {
                   EXPECTED_FORMAT_SCOPE_ENV: scope["approved_scope"], g.PIN_ENV: gui["pin"]}}),
               "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
        script = "\n".join(["set -euo pipefail", *functions,
            'TRAIN_ARGS=(--custom-config-path "${CUSTOM_CONFIG_PATH}")',
            "TRAIN_COMMAND=(not-a-training-program)", tail])
        proc = subprocess.run(["bash", "-c", script], env=env, text=True, capture_output=True, timeout=30)
        if damage:
            assert proc.returncode != 0 and "GUI_RELEASE_PREFLIGHT_FAILED" in proc.stderr
            assert not marker.exists()
        else:
            assert proc.returncode == 0, proc.stderr
            assert marker.exists()
            receipt = json.loads((case.path.parent / "gui-release-pre-submit.json").read_text())
            assert receipt["pin"] == gui["pin"]
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=3)

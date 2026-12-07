"""Fail-closed OSWorld GUI release gate; reads evidence, never deploys or executes GUI.

Real-guest validation must be produced in a separately authorized deployment
window. CPU tests cannot produce a production approval. Receipts are trusted
operator evidence, not a cryptographic attestation of remote execution.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import urllib.request

import yaml

from slime_cua.polar.task_payload import DEFAULT_GUI_ACTION_TIMEOUT_SECONDS, validate_gui_action_timeout
from slime_bridge.launch_scope_guard import _submitted_config_path

ROOT = Path(__file__).resolve().parents[4]
MANIFEST = "configs/polar/gui-execution-source-version.json"
PIN_ENV = "SLIME_CUA_GUI_EXECUTION_APPROVAL"
CORE_FILES = {
    "3rd_party/Custom-OSWorld-Verified/desktop_env/controllers/python.py",
    "3rd_party/Custom-OSWorld-Verified/desktop_env/desktop_env.py",
    "3rd_party/Custom-OSWorld-Verified/desktop_env/server/main.py",
    "3rd_party/Custom-OSWorld-Verified/mm_agents/mage_hybrid_agent.py",
    "src/slime_cua/polar/osworld_runtime.py",
    "src/slime_cua/polar/osworld_harness.py",
    "src/slime_cua/polar/task_payload.py",
}
GUEST = "3rd_party/Custom-OSWorld-Verified/desktop_env/server/main.py"
INSTALL = "3rd_party/Custom-OSWorld-Verified/desktop_env/providers/docker/gui_guest_installation.json"
CORE_FILES.update({INSTALL, "3rd_party/Custom-OSWorld-Verified/desktop_env/providers/docker/gui_install.py",
                   "3rd_party/Custom-OSWorld-Verified/desktop_env/providers/docker/provider.py"})
CHECKS = {
    "new_route_protocol", "gui_success", "guest_timeout",
    "owned_process_group_cleanup", "unrelated_process_preserved",
    "no_replay_on_500_or_disconnect", "remaining_actions_abandoned",
    "execution_error_feedback", "legacy_bash_unchanged",
}
STAGES = {"init_queue_depth", "init_inflight", "ready_depth", "run_inflight",
          "postrun_queue_depth", "postrun_inflight"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path, limit=2 << 20):
    with Path(path).open("rb") as stream:
        raw = stream.read(limit + 1)
    _require(len(raw) <= limit, f"oversize evidence: {path}")
    return raw


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(path):
    value = json.loads(_read(path))
    _require(type(value) is dict, f"expected object: {path}")
    return value


def _when(value):
    _require(type(value) is str, "missing UTC evidence timestamp")
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    _require(parsed.tzinfo is not None, "evidence timestamp must have timezone")
    return parsed


def _scalar(value, config):
    if isinstance(value, str) and "{" in value:
        match = re.fullmatch(r"\{args\.([a-zA-Z_][a-zA-Z0-9_]*)\}", value)
        _require(match is not None and match[1] in config, "unresolved GUI timeout placeholder")
        return config[match[1]]
    return value


def effective_timeout(config):
    template = config.get("polar_task_template", {})
    _require(type(template) is dict, "missing OSWorld task template")
    runtime = template.get("runtime", {})
    agent = template.get("agent", {})
    _require(type(runtime) is dict and type(agent) is dict, "invalid runtime/harness spec")
    _require(runtime.get("import_path") == "slime_cua.polar.osworld_runtime:OSWorldRuntime",
             "GUI release gate requires the OSWorld runtime")
    _require(agent.get("import_path") == "slime_cua.polar.osworld_harness:OSWorldHarness",
             "GUI release gate requires the OSWorld harness")
    kwargs, settings = runtime.get("kwargs", {}), agent.get("settings", {})
    _require(type(kwargs) is dict and type(settings) is dict, "invalid runtime/harness settings")
    # Same precedence as the runtime; validate explicit lower-precedence values too.
    values = []
    for mapping in (kwargs, settings):
        value = _scalar(mapping.get("gui_action_timeout_seconds"), config)
        if value not in (None, ""):
            values.append(validate_gui_action_timeout(value))
    return values[-1] if values else DEFAULT_GUI_ACTION_TIMEOUT_SECONDS


def verify_sources(root=ROOT):
    root = Path(root).resolve()
    raw = _read(root / MANIFEST)
    manifest = json.loads(raw)
    _require(type(manifest) is dict and type(manifest.get("schema_version")) is int
             and manifest["schema_version"] == 2, "unsupported GUI source manifest")
    files = manifest.get("files", {})
    _require(type(files) is dict and CORE_FILES <= set(files), "incomplete paired GUI source lock")
    for rel, expected in files.items():
        path = root / rel
        _require(not Path(rel).is_absolute() and ".." not in Path(rel).parts,
                 "unsafe source manifest path")
        _require(_sha(_read(path)) == expected, f"GUI source drift: {rel}")
    installation = _json(root / INSTALL)
    _require(installation.get("canonical_gui_source_sha256") == files[GUEST], "canonical guest installation mismatch")
    for key in ("gui_units_sha256", "expected_after_sha256"):
        _require(type(installation.get(key)) is str and re.fullmatch(r"[0-9a-f]{64}", installation[key]), "invalid installation SHA")
    _require(manifest.get("guest_composed_sha256") == installation["expected_after_sha256"], "composed guest lock mismatch")
    deployed = manifest.get("deployed_cpu_files", {})
    _require(type(deployed) is dict and CORE_FILES - {GUEST} <= set(deployed), "incomplete deployed host projection lock")
    _require(all(type(v) is str and re.fullmatch(r"[0-9a-f]{64}", v) for v in deployed.values()), "invalid deployed source SHA")
    manifest["_installation"] = installation
    return manifest, _sha(raw)


def _live_status(url):
    with urllib.request.urlopen(url.rstrip("/") + "/rollout/status", timeout=15) as response:
        raw = response.read((2 << 20) + 1)
    _require(len(raw) <= 2 << 20, "oversize rollout status")
    return json.loads(raw)


def approve(config_path, validation_path, *, request=None, expected_pin=None,
            trainer_args=None, runtime_env_json=None, root=ROOT, now=None, status_reader=None):
    path = Path(config_path).resolve()
    if trainer_args is not None:
        _require(_submitted_config_path(trainer_args) == path, "submitted GUI config path changed")
    config_raw = _read(path)
    config = yaml.safe_load(config_raw)
    _require(type(config) is dict, "custom config must be a mapping")
    timeout = effective_timeout(config)
    if request not in (None, ""):
        _require(timeout == validate_gui_action_timeout(request), "requested GUI timeout lost in final YAML/args")
    manifest, manifest_sha = verify_sources(root)
    _require(bool(validation_path), "GUI release is NOT DEPLOYED: actual guest validation receipt required")
    validation_path = Path(validation_path).resolve()
    proof_raw = _read(validation_path)
    proof = json.loads(proof_raw)
    _require(type(proof) is dict and type(proof.get("schema_version")) is int
             and proof["schema_version"] == 1, "invalid deployment receipt")
    _require(proof.get("kind") == "osworld_gui_real_guest_validation"
             and proof.get("real_guest") is True, "CPU-only or unverified GUI receipt is not deployable")
    _require(proof.get("source_manifest_sha256") == manifest_sha, "guest validation is for another source release")
    _require(proof.get("canonical_guest_server_sha256") == manifest["files"][GUEST]
             and proof.get("guest_server_sha256") == manifest["guest_composed_sha256"]
             and proof.get("gui_units_sha256") == manifest["_installation"]["gui_units_sha256"], "composed guest server version mismatch")
    _require(proof.get("guest_route") == "/execute/gui"
             and type(proof.get("gui_action_contract")) is int
             and proof["gui_action_contract"] == 1, "guest route/protocol validation mismatch")
    _require(type(proof.get("deployment_fingerprint")) is str and
             re.fullmatch(r"[0-9a-f]{64}", proof["deployment_fingerprint"]), "missing deployment fingerprint")
    _require(type(proof.get("checks")) is dict and
             all(proof["checks"].get(key) is True for key in CHECKS), "incomplete actual guest validation checks")
    evidence = proof.get("evidence_files")
    _require(type(evidence) is list and 1 <= len(evidence) <= 32, "raw guest probe evidence required")
    for item in evidence:
        _require(type(item) is dict and type(item.get("path")) is str, "invalid evidence reference")
        ref = Path(item["path"])
        if not ref.is_absolute():
            ref = validation_path.parent / ref
        _require(_sha(_read(ref, 8 << 20)) == item.get("sha256"), "guest probe evidence missing or modified")
    now = now or dt.datetime.now(dt.timezone.utc)
    _require(_when(proof.get("validated_at_utc")) <= now + dt.timedelta(seconds=30), "future guest validation")
    age = (now - _when(proof.get("fleet_observed_at_utc"))).total_seconds()
    _require(-30 <= age <= 1800, "fresh installed-fleet validation required (within 30 minutes)")
    url = config.get("polar_rollout_url")
    _require(type(url) is str and url.startswith(("http://", "https://"))
             and proof.get("rollout_url") == url, "GUI receipt rollout endpoint mismatch")
    nodes = proof.get("nodes")
    _require(type(nodes) is list and nodes, "installed fleet evidence required")
    ids = []
    for node in nodes:
        _require(type(node) is dict and type(node.get("node_id")) is str and node["node_id"], "invalid fleet node")
        _require(type(node.get("gateway_url")) is str and node["gateway_url"], "missing verified gateway identity")
        _require(node.get("deployment_fingerprint") == proof["deployment_fingerprint"]
                 and node.get("source_manifest_sha256") == manifest_sha
                 and node.get("canonical_guest_server_sha256") == manifest["files"][GUEST]
                 and node.get("guest_server_sha256") == manifest["guest_composed_sha256"]
                 and node.get("gui_units_sha256") == manifest["_installation"]["gui_units_sha256"]
                 and node.get("deployed_cpu_files") == manifest["deployed_cpu_files"]
                 and node.get("fresh_guest_startup_verified") is True
                 and node.get("installed_pair_verified") is True, "unverified or mixed host/guest fleet")
        ids.append(node["node_id"])
    _require(len(ids) == len(set(ids)), "duplicate fleet node evidence")
    status = (status_reader or _live_status)(url)
    live = status["nodes"]["nodes"]
    _require(len(live) == len(ids) and {n["node_id"] for n in live} == set(ids), "live rollout fleet differs from validated fleet")
    gateways = {node["node_id"]: node["gateway_url"] for node in nodes}
    _require(all(node.get("gateway_url") == gateways[node["node_id"]] for node in live),
             "live gateway address differs from installed-fleet evidence")
    pending = status["pipeline"]["pending_sessions"]
    _require(type(pending) is int and pending == 0, "rollout fleet is not idle")
    for node in live:
        metrics = node.get("metrics")
        _require(type(metrics) is dict and STAGES <= set(metrics), "incomplete live node stage metrics")
        _require(node.get("healthy") is True and node.get("draining") is False
                 and type(node.get("dispatch_reservations")) is int and node["dispatch_reservations"] == 0
                 and all(type(metrics[k]) is int and metrics[k] == 0 for k in STAGES),
                 "rollout node unhealthy or busy")
    pin_data = {"config_path": str(path), "config_sha256": _sha(config_raw),
                "source_manifest_sha256": manifest_sha, "validation_path": str(validation_path),
                "validation_sha256": _sha(proof_raw), "gui_action_timeout_seconds": timeout,
                "rollout_url": url}
    pin = base64.urlsafe_b64encode(json.dumps(pin_data, sort_keys=True).encode()).decode()
    if expected_pin is not None:
        _require(pin == expected_pin, "GUI approval changed before submission")
    if runtime_env_json is not None:
        runtime_env = json.loads(runtime_env_json)
        _require(runtime_env.get("env_vars", {}).get(PIN_ENV) == pin, "GUI runtime approval pin missing or changed")
    return {"status": "PASS", "pin": pin, **pin_data, "validated_node_ids": sorted(ids)}


def validate_runtime_args(args):
    """Called before selecting/entering the trainer; no GPU or guest execution."""
    pin = os.environ.get(PIN_ENV, "")
    _require(pin and len(pin) < 16384, "missing mandatory GUI deployment approval; use guarded OSWorld launcher")
    try:
        data = json.loads(base64.urlsafe_b64decode(pin.encode()))
    except (ValueError, UnicodeError) as exc:
        raise ValueError("invalid GUI approval pin") from exc
    _require(Path(args.custom_config_path).resolve() == Path(data["config_path"]), "final args config path changed")
    _require(effective_timeout(vars(args)) == data["gui_action_timeout_seconds"], "final parsed GUI timeout differs from approved request")
    _require(getattr(args, "polar_rollout_url", None) == data["rollout_url"], "final parsed rollout endpoint changed")
    approve(args.custom_config_path, data["validation_path"], expected_pin=pin)


def main():
    raw = sys.argv[1:]
    sep = raw.index("--") if "--" in raw else len(raw)
    argv = raw[sep + 1:] if sep < len(raw) else None
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--validation", default="")
    parser.add_argument("--request")
    parser.add_argument("--expected-pin")
    parser.add_argument("--runtime-env-json")
    parser.add_argument("--receipt")
    opts = parser.parse_args(raw[:sep])
    if opts.mode == "check" and not (argv and opts.expected_pin and opts.runtime_env_json and opts.receipt):
        parser.error("check requires final argv, approval pin, runtime env and receipt")
    try:
        result = approve(opts.config, opts.validation, request=opts.request,
                         expected_pin=opts.expected_pin, trainer_args=argv,
                         runtime_env_json=opts.runtime_env_json)
        if opts.receipt:
            path = Path(opts.receipt)
            temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
            temporary.write_text(json.dumps(result, indent=2) + "\n")
            temporary.replace(path)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.exit(2, f"GUI_RELEASE_PREFLIGHT_FAILED: {exc}\n")
    print(result["pin"] if opts.mode == "prepare" else "GUI_RELEASE_PREFLIGHT_PASS")


if __name__ == "__main__":
    main()

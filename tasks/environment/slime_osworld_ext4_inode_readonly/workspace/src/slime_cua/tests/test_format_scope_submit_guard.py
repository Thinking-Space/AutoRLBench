"""Configuration-only launch gates; never execute a trainer/Ray/service."""
from __future__ import annotations

import hashlib
import ast
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from slime_bridge.launch_scope_guard import FLAG, approve_config
from slime_bridge.outcome import (
    BUDGET_SPLIT_POLICY, EXPECTED_FORMAT_SCOPE_ENV, OutcomeContractError,
    validate_learning_options,
)
from test_budget_split_grpo_policy import a

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/polar/run_osworld_slime_grpo.sh"


def config_file(tmp_path, value=False, *, present=True, policy=BUDGET_SPLIT_POLICY):
    config = {"polar_model_failure_policy": policy}
    if present:
        config[FLAG] = value
    path = tmp_path / "rendered.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.mark.parametrize("value", [True, 1, "true", "YES", " on ", "1"])
def test_explicit_true_requests_use_actual_bridge_boolean_reader(tmp_path, value):
    proof = approve_config(config_file(tmp_path, True), request=value)
    assert proof["approved_scope"] == proof["requested_scope"] == "whole_trajectory"


@pytest.mark.parametrize("value", [False, 0, "false", "NO", " off ", "0"])
def test_explicit_false_allows_legacy_missing_field(tmp_path, value):
    proof = approve_config(config_file(tmp_path, present=False), request=value)
    assert proof["approved_scope"] == "terminal_only" and not proof["yaml_flag_present"]


@pytest.mark.parametrize("env_request", [None, ""])
@pytest.mark.parametrize("value", [False, True])
def test_unset_or_empty_env_respects_direct_yaml(tmp_path, env_request, value):
    proof = approve_config(config_file(tmp_path, value), request=env_request)
    assert proof["requested_scope"] is None
    assert proof["effective_scope_args"][FLAG] is value


@pytest.mark.parametrize("value,present,env_request", [(False, False, "true"), (False, True, "true"), (True, True, "false")])
def test_explicit_request_mismatch_is_not_silently_overwritten(tmp_path, value, present, env_request):
    path = config_file(tmp_path, value, present=present)
    before = path.read_bytes()
    with pytest.raises(OutcomeContractError, match="requested format-failure scope"):
        approve_config(path, request=env_request)
    assert path.read_bytes() == before


@pytest.mark.parametrize("bad", ["maybe", 2, -1, 1.0, [], {}])
def test_invalid_request_fails(tmp_path, bad):
    with pytest.raises(OutcomeContractError, match="invalid boolean"):
        approve_config(config_file(tmp_path), request=bad)


@pytest.mark.parametrize("bad", [None, "maybe", 2, 1.0, [], {}])
def test_invalid_yaml_boolean_fails(tmp_path, bad):
    with pytest.raises(OutcomeContractError, match="invalid boolean"):
        approve_config(config_file(tmp_path, bad))


@pytest.mark.parametrize("policy", ["disabled", "format_terminal_v1", "terminal_turn_budget_v2"])
def test_enabled_requires_actual_v3_policy(tmp_path, policy):
    with pytest.raises(OutcomeContractError, match="requires budget_split"):
        approve_config(config_file(tmp_path, True, policy=policy), request="true")


def final_check(path, **overrides):
    prepared = approve_config(path)
    kwargs = dict(expected_scope=prepared["approved_scope"], expected_sha256=prepared["config_sha256"],
                  trainer_args=["--custom-config-path", str(path)],
                  runtime_env_json=json.dumps({"env_vars": {EXPECTED_FORMAT_SCOPE_ENV: prepared["approved_scope"]}}))
    kwargs.update(overrides)
    return approve_config(path, **kwargs)


@pytest.mark.parametrize("argv", [[], ["--custom-config-path"], ["--custom-config-path", "--load"],
    ["--custom-config-path="], ["--polar-format-failure-train-entire-trajectory", "true"]])
def test_missing_or_unsupported_submitted_args_fail(tmp_path, argv):
    with pytest.raises(OutcomeContractError):
        final_check(config_file(tmp_path), trainer_args=argv)


def test_actual_submitted_path_must_be_unique_and_approved(tmp_path):
    path = config_file(tmp_path)
    with pytest.raises(OutcomeContractError, match="exactly one"):
        final_check(path, trainer_args=["--custom-config-path", str(path), "--custom-config-path=" + str(path)])
    with pytest.raises(OutcomeContractError, match="differs"):
        final_check(path, trainer_args=["--custom-config-path", str(tmp_path / "other.yaml")])
    assert final_check(path, trainer_args=["--custom-config-path=" + str(path)])["submitted_args_checked"]


def test_changed_yaml_is_rejected_even_if_scope_still_matches(tmp_path):
    path = config_file(tmp_path, True)
    digest = approve_config(path)["config_sha256"]
    path.write_text(path.read_text() + "# Changed after approval\n")
    with pytest.raises(OutcomeContractError, match="YAML changed"):
        final_check(path, expected_sha256=digest)


@pytest.mark.parametrize("runtime", [{}, {"env_vars": {}}, {"env_vars": []},
    {"env_vars": {EXPECTED_FORMAT_SCOPE_ENV: "terminal_only"}}])
def test_runtime_args_pin_is_required_and_matches(tmp_path, runtime):
    with pytest.raises(OutcomeContractError):
        final_check(config_file(tmp_path, True), runtime_env_json=json.dumps(runtime))


@pytest.mark.parametrize("actual,pin", [(True, "terminal_only"), (False, "whole_trajectory"), (False, "garbage")])
def test_actual_parsed_args_are_checked_before_learning(monkeypatch, actual, pin):
    monkeypatch.setenv(EXPECTED_FORMAT_SCOPE_ENV, pin)
    with pytest.raises(OutcomeContractError, match="scope"):
        validate_learning_options(a(**{FLAG: actual}))


@pytest.mark.parametrize("actual", [False, True])
def test_matching_final_args_and_unpinned_direct_usage_remain_valid(monkeypatch, actual):
    monkeypatch.setenv(EXPECTED_FORMAT_SCOPE_ENV, "whole_trajectory" if actual else "terminal_only")
    validate_learning_options(a(**{FLAG: actual}))
    monkeypatch.delenv(EXPECTED_FORMAT_SCOPE_ENV)
    validate_learning_options(a(**{FLAG: actual}))


@pytest.mark.parametrize("value,present,env_request,passes", [
    (False, False, "true", False), (False, True, "true", False),
    (True, True, "false", False), (True, True, None, True),
    (False, False, None, True), ("placeholder", True, "true", True),
    ("placeholder", True, "0", True), (False, False, "invalid", False),
])
def test_actual_renderer_and_early_approval_seam(tmp_path, value, present, env_request, passes):
    source = LAUNCHER.read_text()
    marker = '"${PYTHON_BIN}" - "${CUSTOM_CONFIG_TEMPLATE}" "${CUSTOM_CONFIG_PATH}" "${TEMPLATE_VARS}" <<\'PY\'\n'
    renderer = source.split(marker, 1)[1].split("\nPY\n", 1)[0]
    allowlist = "\n".join(l for l in source.splitlines() if l.startswith(("TEMPLATE_VARS=", "TEMPLATE_VARS+=")))
    request_line = next(l for l in source.splitlines() if l.startswith("_POLAR_FORMAT_SCOPE_REQUEST="))
    export_line = next(l for l in source.splitlines() if l.startswith("export POLAR_FORMAT_FAILURE_TRAIN_ENTIRE_TRAJECTORY="))
    guard_stage = source[source.index("_polar_format_scope_guard() {"):source.index("# Slime GPU layout.")]
    template = config_file(tmp_path, value, present=present)
    if value == "placeholder":
        template.write_text(template.read_text().replace("placeholder", "${POLAR_FORMAT_FAILURE_TRAIN_ENTIRE_TRAJECTORY}"))
    env = {**os.environ, "BASH_ENV": "", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
           "PROJECT_ROOT": str(ROOT), "PYTHON_BIN": sys.executable,
           "CUSTOM_CONFIG_TEMPLATE": str(template), "CUSTOM_CONFIG_PATH": str(tmp_path / "final.yaml")}
    for name in re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", allowlist):
        env.setdefault(name, "")
    for name in ["POLAR_RESULT_TRANSPORT", "POLAR_BULK_RESULT_URL", "POLAR_EPISODE_MAX_BYTES",
                 "POLAR_EPISODE_MAX_WIRE_BYTES", "POLAR_EPISODE_FETCH_RETRIES", "POLAR_FORMAT_FAILURE_TRAIN_ENTIRE_TRAJECTORY"]:
        env.pop(name, None)
    if env_request is not None:
        env["POLAR_FORMAT_FAILURE_TRAIN_ENTIRE_TRAJECTORY"] = env_request
    script = "\n".join(["set -euo pipefail", request_line, export_line, allowlist,
                         marker + renderer + "\nPY", guard_stage, "echo APPROVAL_REACHED"])
    result = subprocess.run(["bash", "-c", script], env=env, text=True, capture_output=True, timeout=30)
    assert (result.returncode == 0) is passes, (result.stdout, result.stderr)
    assert ("APPROVAL_REACHED" in result.stdout) is passes
    if not passes:
        assert "FORMAT_SCOPE_PREFLIGHT_FAILED" in result.stderr


def test_actual_slime_yaml_overlay_and_post_parse_scope_pin(tmp_path, monkeypatch):
    source = ROOT / "slime/slime/utils/arguments.py"
    tree = ast.parse(source.read_text())
    blocks = [n for n in ast.walk(tree) if isinstance(n, ast.If)
              and ast.unparse(n.test) == "args.custom_config_path"]
    assert len(blocks) == 1
    path = config_file(tmp_path, True)
    args = a(custom_config_path=str(path), **{FLAG: False})
    exec(compile(ast.fix_missing_locations(ast.Module(body=blocks, type_ignores=[])), str(source), "exec"),
         {"args": args, "yaml": yaml, "logger": SimpleNamespace(info=lambda *a: None)})
    assert getattr(args, FLAG) is True
    monkeypatch.setenv(EXPECTED_FORMAT_SCOPE_ENV, "whole_trajectory")
    validate_learning_options(args)
    setattr(args, FLAG, False)
    with pytest.raises(OutcomeContractError, match="final args"):
        validate_learning_options(args)


def run_actual_submit_tail(tmp_path, *, scope="whole_trajectory", pin=None, mutate=False, duplicate=False, bad_receipt=False):
    """Execute only the actual final argv/check/submit tail, with Ray a file-writing stub."""
    source = LAUNCHER.read_text()
    tail = source[source.index("TRAIN_ARGS=( "):]
    arrays = set(re.findall(r"\$\{([A-Z_]+)\[@\]\}", tail)) - {"TRAIN_ARGS", "TRAIN_COMMAND"}
    guard = source[source.index("_polar_format_scope_guard() {"):].split("\n}\n", 1)[0] + "\n}\n"
    path = config_file(tmp_path, scope == "whole_trajectory")
    proof = approve_config(path)
    if mutate:
        path.write_text(path.read_text() + "# Drift\n")
    marker = tmp_path / "submitted.json"
    ray = tmp_path / "fake-ray"
    ray.write_text(f"#!{sys.executable}\nimport os,sys,json\nopen(os.environ['FAKE_RAY_MARKER'],'w').write(json.dumps(sys.argv[1:]))\n")
    ray.chmod(0o700)
    env = {**os.environ, **{name: "0" for name in re.findall(r"\$\{([A-Z_]+)", tail)}}
    env.update(PROJECT_ROOT=str(ROOT), PYTHON_BIN=sys.executable, CUSTOM_CONFIG_PATH=str(path), RUN_ROOT=str(tmp_path),
               RAY_BIN=str(ray), RAY_DASHBOARD_ADDRESS="http://not-used", FAKE_RAY_MARKER=str(marker),
               _POLAR_FORMAT_SCOPE_REQUEST="true" if scope == "whole_trajectory" else "false",
               _APPROVED_FORMAT_SCOPE=scope, _APPROVED_FORMAT_CONFIG_SHA=proof["config_sha256"],
               RUNTIME_ENV_JSON=json.dumps({"env_vars": {EXPECTED_FORMAT_SCOPE_ENV: pin or scope}}),
               CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    # Isolate the pre-existing format gate here. The mandatory GUI release gate
    # (including the actual combined submit tail) has its own CPU-only tests.
    declarations = [f"{name}=()" for name in sorted(arrays)] + [
        "TRAIN_COMMAND=(fake-training-entrypoint)", "_polar_gui_release_guard() { :; }",
    ]
    if duplicate:
        declarations += ["MODEL_EXTRA_ARGS=(--custom-config-path " + shlex.quote(str(path)) + ")"]
    if bad_receipt:
        (tmp_path / "format-scope-pre-submit.json").mkdir()
    script = "\n".join(["set -euo pipefail", guard, *declarations, tail])
    result = subprocess.run(["bash", "-c", script], env=env, text=True, capture_output=True, timeout=30)
    return result, marker, tmp_path / "format-scope-pre-submit.json"


@pytest.mark.parametrize("damage", ["mutate", "pin", "duplicate", "receipt"])
def test_actual_final_submit_seam_never_calls_ray_on_failed_guard(tmp_path, damage):
    result, marker, _ = run_actual_submit_tail(tmp_path, mutate=damage == "mutate",
        pin="terminal_only" if damage == "pin" else None, duplicate=damage == "duplicate", bad_receipt=damage == "receipt")
    assert result.returncode != 0, result.stdout
    assert "FORMAT_SCOPE_PREFLIGHT_FAILED" in result.stderr, result.stderr
    assert not marker.exists()


@pytest.mark.parametrize("scope", ["terminal_only", "whole_trajectory"])
def test_actual_submit_seam_checks_exact_argv_and_writes_receipt(tmp_path, scope):
    result, marker, receipt = run_actual_submit_tail(tmp_path, scope=scope)
    assert result.returncode == 0, result.stderr
    argv = json.loads(marker.read_text())
    assert argv[:2] == ["job", "submit"]
    assert argv.count("--custom-config-path") == 1
    assert argv[argv.index("--") + 1] == "fake-training-entrypoint"
    proof = json.loads(receipt.read_text())
    assert proof["approved_scope"] == scope
    assert proof["submitted_args_checked"] and proof["runtime_args_pin_checked"]


def test_guard_order_and_runtime_pin_wiring():
    source = LAUNCHER.read_text()
    assert source.index('_POLAR_FORMAT_SCOPE_REQUEST=') < source.index('export POLAR_FORMAT_FAILURE_TRAIN_ENTIRE_TRAJECTORY=')
    assert source.index('_polar_format_scope_guard prepare') < source.index('# Slime GPU layout.')
    assert source.index('_polar_format_scope_guard check') < source.index('"${RAY_BIN}" job submit')
    assert '\\"' + EXPECTED_FORMAT_SCOPE_ENV + '\\": \\"${_APPROVED_FORMAT_SCOPE}\\"' in source

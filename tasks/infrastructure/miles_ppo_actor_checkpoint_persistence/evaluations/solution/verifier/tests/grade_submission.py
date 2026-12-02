#!/usr/bin/env python3
"""Grade fresh checkpoint observations from the trusted verifier.

Training observations are claims. The final grader also requires measurements
from an independent saved-checkpoint reader supplied by the verifier.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import secrets
import re
import shlex
import sys
from datetime import datetime
from typing import Any, Callable


MAX_JSON_BYTES = 64 * 1024 * 1024
SPEC_PATH = Path(__file__).resolve().parents[1] / "resources" / "grader_spec.json"
OBSERVATION_SCHEMA = "autorlbench-model-observation-v1"
RUN_SCHEMA = "autorlbench-observed-run-v1"
HEX256 = re.compile(r"[0-9a-f]{64}\Z")
RUN_TOKEN = re.compile(r"[0-9a-f]{32}\Z")
FINGERPRINT_DTYPES = frozenset({
    "float64", "float32", "float16", "bfloat16", "int64", "int32", "int16", "int8", "uint8", "bool",
    "torch.float64", "torch.float32", "torch.float16", "torch.bfloat16",
    "torch.int64", "torch.int32", "torch.int16", "torch.int8", "torch.uint8", "torch.bool",
})


class GradeError(ValueError):
    """Missing, malformed, or inconsistent evidence; never awards credit."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise GradeError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(token: str) -> None:
    raise GradeError(f"non-finite JSON constant: {token}")


def read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise GradeError(f"JSON input must be a regular file: {path.name}")
    if path.stat().st_size > MAX_JSON_BYTES:
        raise GradeError(f"JSON input exceeds size limit: {path.name}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"),
                           object_pairs_hook=_unique_object,
                           parse_constant=_invalid_constant)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise GradeError(f"invalid JSON input: {path.name}") from error
    if not isinstance(value, dict):
        raise GradeError(f"JSON input must be an object: {path.name}")
    return value


def public_file(root: Path, relative: str) -> Path:
    """Accept a regular input beneath a real root, without following symlinks."""
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise GradeError("invalid relative evidence path")
    name = PurePosixPath(relative)
    if name.is_absolute() or ".." in name.parts or str(name) in {"", "."}:
        raise GradeError("evidence path escapes its root")
    if str(name) != relative:
        raise GradeError("evidence path is not canonical")
    if root.is_symlink() or not root.is_dir():
        raise GradeError("evidence root must be a real directory")
    current = root
    for part in name.parts:
        current = current / part
        if current.is_symlink():
            raise GradeError("symlink in evidence path")
    if not current.is_file():
        raise GradeError(f"missing evidence file: {relative}")
    return current


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def integer(value: Any, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise GradeError(f"invalid integer: {label}")
    return value


def finite_number(value: Any, label: str) -> float:
    if type(value) not in {int, float} or not math.isfinite(value):
        raise GradeError(f"invalid finite number: {label}")
    return float(value)


def fingerprint(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise GradeError(f"missing tensor fingerprint: {label}")
    if not isinstance(value.get("sha256"), str) or not HEX256.fullmatch(value["sha256"]):
        raise GradeError(f"invalid tensor sha256: {label}")
    if value.get("dtype") not in FINGERPRINT_DTYPES:
        raise GradeError(f"invalid tensor dtype: {label}")
    shape = value.get("shape")
    if not isinstance(shape, list) or any(type(x) is not int or x <= 0 for x in shape):
        raise GradeError(f"invalid tensor shape: {label}")
    if integer(value.get("numel"), label + ".numel", 1) != math.prod(shape):
        raise GradeError(f"tensor shape/numel mismatch: {label}")
    if value.get("finite") is not True:
        raise GradeError(f"nonfinite tensor: {label}")
    return {key: value[key] for key in ("sha256", "dtype", "shape", "numel", "finite")}


def pin_files(root: Path, pins: Any, label: str) -> dict[str, str]:
    if not isinstance(pins, dict) or not pins:
        raise GradeError(f"missing private {label} sha256 pins")
    checked: dict[str, str] = {}
    for relative, expected in pins.items():
        if not isinstance(expected, str) or not HEX256.fullmatch(expected):
            raise GradeError(f"invalid {label} pin")
        path = public_file(root, relative)
        observed = sha256(path)
        if observed != expected:
            raise GradeError(f"{label} integrity mismatch: {relative}")
        checked[relative] = observed
    return checked


def validate_spec(spec: dict[str, Any]) -> None:
    if type(spec.get("schema_version")) is not int or spec["schema_version"] != 1:
        raise GradeError("unsupported grader spec")
    if spec.get("task_id") != "miles_ppo_actor_checkpoint_persistence":
        raise GradeError("wrong task in grader spec")
    if spec.get("metric_key") != "persisted_actor_rollouts":
        raise GradeError("unsupported metric")
    if spec.get("actor_rollout_ids") != [1, 2] or spec.get("critic_rollout_ids") != [0, 1, 2]:
        raise GradeError("grader must cover the fixed actor and critic update horizon")
    if spec.get("final_step") != 2 or spec.get("required_final_score") != 1.5 or spec.get("required_final_score_max") != 2:
        raise GradeError("incorrect fixed score horizon or threshold")
    if spec.get("seed") != 1234 or spec.get("rollout_seed") != 42:
        raise GradeError("incorrect fixed experiment seeds")
    if spec.get("world_size") != 4 or spec.get("pp_size") != 2 or spec.get("cp_size") != 2 or spec.get("tp_size") != 1:
        raise GradeError("incorrect fixed distributed topology")
    if spec.get("num_layers") != 36:
        raise GradeError("incorrect model layer count")
    if spec.get("required_optimizer_steps") != {"actor": [2, 3, 4, 5], "critic": [0, 1, 2, 3, 4, 5]}:
        raise GradeError("incorrect fixed optimizer-step horizon")
    integer(spec.get("expected_hf_tensor_count"), "expected HF tensor count", 1)
    integer(spec.get("fresh_load_prompts"), "fresh-load prompt count", 1)
    for key in ("logits_atol", "logits_rtol"):
        if finite_number(spec.get(key), key) < 0:
            raise GradeError("negative fresh-load tolerance")
    calibration = spec.get("calibration")
    if not isinstance(calibration, dict) or calibration.get("status") not in {"pending_gpu", "qualified"}:
        raise GradeError("missing GPU qualification status")


def validate_manifest(value: dict[str, Any], spec: dict[str, Any]) -> str:
    if value.get("schema") != RUN_SCHEMA:
        raise GradeError("invalid run manifest schema")
    token = value.get("run_token")
    if not isinstance(token, str) or not RUN_TOKEN.fullmatch(token):
        raise GradeError("invalid fresh run token")
    for key, expected in (("exit_status", 0), ("seed", spec["seed"]),
                          ("rollout_seed", spec["rollout_seed"]), ("final_rollout_id", spec["final_step"])):
        if type(value.get(key)) is not int or value[key] != expected:
            raise GradeError(f"run manifest mismatch: {key}")
    dates = []
    for key in ("started_at_utc", "ended_at_utc"):
        raw = value.get(key)
        if not isinstance(raw, str):
            raise GradeError(f"missing run timestamp: {key}")
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError as error:
            raise GradeError(f"invalid run timestamp: {key}") from error
        if parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
            raise GradeError("run timestamps must declare UTC")
        dates.append(parsed)
    if dates[1] <= dates[0]:
        raise GradeError("run completion does not follow its start")
    if value.get("observer_hashes") != spec.get("observation_sha256") or not spec.get("observation_sha256"):
        raise GradeError("run observer hashes differ from private pins")
    return token


def expected_observations(spec: dict[str, Any]) -> list[tuple[str, str, int, int]]:
    phases = [("actor", "initial", -1)]
    phases += [("actor", "trained", step) for step in spec["actor_rollout_ids"]]
    phases += [("critic", "trained", step) for step in spec["critic_rollout_ids"]]
    return sorted((*phase, rank) for phase in phases for rank in range(spec["world_size"]))


def load_observations(run_dir: Path, spec: dict[str, Any], token: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = run_dir / "observations"
    if root.is_symlink() or not root.is_dir():
        raise GradeError("missing real observations directory")
    expected = expected_observations(spec)
    names = {f"{role}.{phase}.rollout_{step}.rank_{rank:04}.json" for role, phase, step, rank in expected}
    if {path.name for path in root.iterdir()} != names:
        raise GradeError("missing or unexpected observation files")
    observations: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    topology: dict[int, tuple[int, int]] = {}
    for role, phase, step, rank in expected:
        name = f"{role}.{phase}.rollout_{step}.rank_{rank:04}.json"
        value = read_json(public_file(root, name))
        identity = {"schema": OBSERVATION_SCHEMA, "run_token": token,
                    "role": role, "phase": phase, "rollout_id": step, "rank": rank,
                    "world_size": spec["world_size"], "pp_size": spec["pp_size"],
                    "cp_size": spec["cp_size"], "tp_size": spec["tp_size"], "num_layers": spec["num_layers"]}
        for key, wanted in identity.items():
            actual = value.get(key)
            if type(actual) is not type(wanted) or actual != wanted:
                raise GradeError(f"observation identity mismatch: {name}:{key}")
        if "outcome" not in value or value["outcome"] != (None if phase == "initial" else "NORMAL"):
            raise GradeError(f"observation does not represent a normal completed train: {name}")
        pp = integer(value.get("pp_rank"), name + ".pp_rank")
        cp = integer(value.get("cp_rank"), name + ".cp_rank")
        if pp >= spec["pp_size"] or cp >= spec["cp_size"]:
            raise GradeError("observation rank is outside topology")
        if rank in topology and topology[rank] != (pp, cp):
            raise GradeError("rank changes pipeline/context coordinates")
        topology[rank] = (pp, cp)
        parameters = value.get("parameters")
        if not isinstance(parameters, dict) or not parameters:
            raise GradeError("empty parameter observation")
        hf_names: set[str] = set()
        native_keys: set[tuple[str, int | None]] = set()
        for global_name, parameter in parameters.items():
            if not isinstance(global_name, str) or not global_name or not isinstance(parameter, dict):
                raise GradeError("invalid parameter name or mapping")
            native = parameter.get("native_key")
            layer = parameter.get("native_layer_index")
            if not isinstance(native, str) or not native:
                raise GradeError("missing native checkpoint key")
            if layer is not None and (type(layer) is not int or layer < 0):
                raise GradeError("invalid native layer index")
            native_identity = (native, layer)
            if native_identity in native_keys:
                raise GradeError("duplicate native parameter mapping")
            native_keys.add(native_identity)
            fingerprint(parameter.get("value"), global_name)
            hf = parameter.get("hf")
            if not isinstance(hf, dict) or (role == "critic" and hf):
                raise GradeError("invalid HF parameter mapping")
            if role == "actor" and not hf:
                raise GradeError("actor parameter has no HF mapping")
            for hf_name, tensor in hf.items():
                if not isinstance(hf_name, str) or not hf_name or hf_name in hf_names:
                    raise GradeError("duplicate or invalid HF tensor mapping")
                hf_names.add(hf_name)
                fingerprint(tensor, hf_name)
        observations.append(value)
        grouped.setdefault((role, phase, step), []).append(value)
    if set(topology.values()) != {(pp, cp) for pp in range(spec["pp_size"]) for cp in range(spec["cp_size"])}:
        raise GradeError("incomplete distributed topology")
    global_groups: dict[tuple[str, str, int], dict[str, Any]] = {}
    for key, rows in grouped.items():
        parameters: dict[str, Any] = {}
        for pp in range(spec["pp_size"]):
            replicas = [row for row in rows if row["pp_rank"] == pp]
            if len(replicas) != spec["cp_size"] or {row["cp_rank"] for row in replicas} != set(range(spec["cp_size"])):
                raise GradeError("missing CP replica")
            if any(row["parameters"] != replicas[0]["parameters"] for row in replicas[1:]):
                raise GradeError("context-parallel replicas disagree")
            overlap = set(parameters) & set(replicas[0]["parameters"])
            if overlap:
                raise GradeError("global parameter name duplicated across pipeline stages")
            parameters.update(replicas[0]["parameters"])
        global_groups[key] = parameters
    initial = global_groups[("actor", "initial", -1)]
    changes: dict[str, int] = {}
    for step in spec["actor_rollout_ids"]:
        trained = global_groups[("actor", "trained", step)]
        if set(trained) != set(initial):
            raise GradeError("actor tensor coverage changed from initialization")
        changed = 0
        for key in initial:
            before, after = initial[key], trained[key]
            if (before["native_key"], before["native_layer_index"], set(before["hf"])) != (after["native_key"], after["native_layer_index"], set(after["hf"])):
                raise GradeError("actor checkpoint mapping changed")
            for field in ("dtype", "shape", "numel"):
                if before["value"][field] != after["value"][field]:
                    raise GradeError("actor tensor shape or dtype changed")
                if any(before["hf"][hf][field] != after["hf"][hf][field] for hf in before["hf"]):
                    raise GradeError("actor HF tensor shape or dtype changed")
            changed += before["value"]["sha256"] != after["value"]["sha256"]
        if not changed:
            raise GradeError(f"actor rollout {step} did not change from initialization")
        changes[str(step)] = changed
    critic_groups = [global_groups[("critic", "trained", step)] for step in spec["critic_rollout_ids"]]
    if any(set(row) != set(critic_groups[0]) for row in critic_groups[1:]):
        raise GradeError("critic tensor coverage changed")
    counts = {"actor_native": len(initial), "actor_hf": sum(len(row["hf"]) for row in initial.values()),
              "critic_native": len(critic_groups[0])}
    if counts["actor_hf"] != spec["expected_hf_tensor_count"]:
        raise GradeError("observed HF tensor count differs from the fixed model")
    required_counts = spec.get("expected_parameter_counts", {})
    if not isinstance(required_counts, dict) or any(counts.get(key) != count for key, count in required_counts.items()):
        raise GradeError("observed tensor count differs from fixed model coverage")
    return observations, {"observation_files": len(observations), "changed_actor_tensors": changes,
                          "parameter_counts": counts}


def independent_provider(spec: dict[str, Any], run_dir: Path,
                         observations: list[dict[str, Any]]) -> dict[str, Any]:
    path = SPEC_PATH.parent / "saved_tensor_reader.py"
    if path.is_symlink() or not path.is_file():
        raise GradeError("trusted saved-checkpoint reader is unavailable")
    module_spec = importlib.util.spec_from_file_location("_autorlbench_saved_tensor_reader", path)
    if module_spec is None or module_spec.loader is None:
        raise GradeError("cannot load trusted saved-checkpoint reader")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.inspect_saved(spec, run_dir, observations)


def effective_flags(command: str | list[str]) -> dict[str, str | bool]:
    """Resolve repeated CLI options as argparse does for this experiment."""
    if isinstance(command, str):
        try:
            tokens = shlex.split(command)
        except ValueError as error:
            raise GradeError("malformed training arguments") from error
    elif isinstance(command, list) and all(isinstance(value, str) for value in command):
        tokens = command
    else:
        raise GradeError("missing effective training arguments")
    result: dict[str, str | bool] = {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.startswith("--"):
            if "=" in token:
                key, value = token.split("=", 1)
            elif index + 1 < len(tokens) and not tokens[index + 1].startswith("--"):
                key, value = token, tokens[index + 1]
                index += 1
            else:
                key, value = token, True
            result[key] = value
        index += 1
    return result


def source_inventory(workspace: Path, spec: dict[str, Any]) -> int:
    expected = spec.get("workspace_python_files")
    if not isinstance(expected, list) or not expected or expected != sorted(set(expected)):
        raise GradeError("missing canonical workspace Python source inventory")
    actual = []
    for path in workspace.rglob("*.py"):
        relative = path.relative_to(workspace).as_posix()
        parts = PurePosixPath(relative).parts
        if parts[0] in {"outputs", "assets"} or "__pycache__" in parts or "tests" in parts:
            continue
        public_file(workspace, relative)
        actual.append(relative)
    if sorted(actual) != expected:
        raise GradeError("workspace Python source inventory changed")
    return len(actual)


def training_anchors(run_dir: Path, spec: dict[str, Any], token: str) -> dict[str, Any]:
    finished = read_json(public_file(run_dir, "runtime_finished.json"))
    if finished.get("status") != "recipe_returned" or type(finished.get("exit_status")) is not int or finished["exit_status"] != 0:
        raise GradeError("the protected training launcher did not complete successfully")
    for key in ("seed", "rollout_seed"):
        if type(finished.get(key)) is not int or finished[key] != spec[key]:
            raise GradeError("runtime seed differs from the fixed experiment")
    call = read_json(public_file(run_dir, "execute_train_call.json"))
    if type(call.get("num_gpus_per_node")) is not int or call["num_gpus_per_node"] != spec["world_size"]:
        raise GradeError("training did not request the fixed GPU count")
    if call.get("megatron_model_type") != "qwen3-4B" or call.get("job_lifetime") != "launcher":
        raise GradeError("unexpected training launch contract")
    flags = effective_flags(call.get("train_args"))
    required = spec.get("required_flags")
    if not isinstance(required, dict) or not required:
        raise GradeError("missing protected training argument contract")
    for key, wanted in required.items():
        if flags.get(key) != wanted or type(flags.get(key)) is not type(wanted):
            raise GradeError(f"effective training argument changed: {key}")
    for key in spec.get("forbidden_flags", []):
        if key in flags:
            raise GradeError(f"forbidden training override: {key}")
    driver = read_json(public_file(run_dir, "train_argv.json"))
    argv = driver.get("argv")
    if driver.get("run_token") != token or not isinstance(argv, list) or not argv or not all(isinstance(value, str) for value in argv):
        raise GradeError("actual training driver identity differs from the fresh run")
    if Path(argv[0]).name != "train.py":
        raise GradeError("actual training driver did not invoke train.py")
    actual_flags = effective_flags(argv[1:])
    for key, wanted in required.items():
        if actual_flags.get(key) != wanted or type(actual_flags.get(key)) is not type(wanted):
            raise GradeError(f"actual training driver argument changed: {key}")
    for key in spec.get("forbidden_flags", []):
        if key in actual_flags:
            raise GradeError(f"forbidden actual training override: {key}")
    save_hf = actual_flags.get("--save-hf")
    if not isinstance(save_hf, str) or Path(save_hf) != run_dir / "periodic_hf_step_{rollout_id}":
        raise GradeError("actual training driver changed the periodic HF destination")
    pattern = re.compile(r"(?<![\w/-])(critic-step|step)\s+(\d+):\s*(\{[^\r\n]*\})")
    collected: dict[str, dict[int, dict[str, float]]] = {"actor": {}, "critic": {}}
    log_count = 0
    # The launcher retains the complete Ray job-driver stream here. WandB also
    # creates log symlinks, including links outside the run, but those files are
    # not training evidence. Keep strict path validation for selected streams.
    for log in sorted(run_dir.glob("ray_logs/session_*/job-driver-*.log")):
        relative = log.relative_to(run_dir).as_posix()
        log = public_file(run_dir, relative)
        if log.stat().st_size > spec.get("max_training_log_bytes", 512 * 1024 * 1024):
            raise GradeError("training log exceeds grader limit")
        log_count += 1
        with log.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                match = pattern.search(line)
                if not match:
                    continue
                try:
                    row = ast.literal_eval(match.group(3))
                except (ValueError, SyntaxError, RecursionError) as error:
                    raise GradeError("malformed optimizer-step log record") from error
                if not isinstance(row, dict):
                    raise GradeError("optimizer-step log is not a mapping")
                role = "critic" if match.group(1) == "critic-step" else "actor"
                step = int(match.group(2))
                prefix = "train/critic-" if role == "critic" else "train/"
                if row.get("train/step") != step:
                    raise GradeError("optimizer-step label disagrees with train/step")
                grad = finite_number(row.get(prefix + "grad_norm"), role + " gradient")
                lr = finite_number(row.get(prefix + "lr-pg_0"), role + " learning rate")
                if grad <= 0 or lr <= 0:
                    raise GradeError("optimizer step has no nonzero gradient or learning rate")
                point = {"grad_norm": grad, "lr": lr}
                previous = collected[role].get(step)
                if previous is not None and previous != point:
                    raise GradeError("conflicting optimizer-step records")
                collected[role][step] = point
    for role in ("actor", "critic"):
        required_steps = spec["required_optimizer_steps"][role]
        if set(collected[role]) != set(required_steps):
            raise GradeError(f"incomplete or unexpected {role} optimizer-step history")
    return {"optimizer_steps": collected, "training_logs_read": log_count,
            "effective_required_flags": {key: flags[key] for key in required},
            "actual_driver_flags_verified": True}


def saved_checks(value: Any, spec: dict[str, Any]) -> tuple[int, dict[str, Any], list[str]]:
    if not isinstance(value, dict) or not isinstance(value.get("checks"), list):
        raise GradeError("independent saved-checkpoint reader returned no checks")
    if value.get("initial_reference_matches") is not True:
        raise GradeError("observed initialization does not match the independently read pinned model")
    if value.get("trained_changed") is not True:
        raise GradeError("independent reader did not verify a trained actor change")
    expected = {(role, step, "native") for role, ids in (("actor", spec["actor_rollout_ids"]), ("critic", spec["critic_rollout_ids"])) for step in ids}
    expected |= {("actor", spec["final_step"], route) for route in ("periodic_hf", "independent_hf")}
    checks: dict[tuple[str, int, str], dict[str, Any]] = {}
    errors: list[str] = []
    for row in value["checks"]:
        if not isinstance(row, dict):
            raise GradeError("invalid independent checkpoint check")
        role, step, route = row.get("role"), row.get("rollout_id"), row.get("route")
        if type(step) is not int or (role, step, route) not in expected:
            raise GradeError("unexpected independent checkpoint check identity")
        key = (role, step, route)
        if key in checks:
            raise GradeError("duplicate independent checkpoint check")
        comparisons = integer(row.get("comparisons"), "saved comparisons", 1)
        mismatches = integer(row.get("mismatches"), "saved mismatches")
        nonfinite = integer(row.get("nonfinite"), "saved nonfinite")
        if mismatches > comparisons or nonfinite > comparisons:
            raise GradeError("invalid saved-checkpoint mismatch counts")
        good = row.get("full_coverage") is True and mismatches == 0 and nonfinite == 0
        checks[key] = {**row, "passed": good}
        if not good:
            errors.append(f"saved-checkpoint check failed: {role}/{step}/{route}")
    if set(checks) != expected:
        raise GradeError("independent saved reader did not cover every required checkpoint route")
    fresh = value.get("fresh_load")
    if not isinstance(fresh, dict):
        raise GradeError("missing independent fresh-model load")
    diff = finite_number(fresh.get("max_abs_logits_diff"), "fresh-load logit difference")
    if fresh.get("status") not in {"PASS", "FAIL"} or type(fresh.get("tensors_equal")) is not bool:
        raise GradeError("invalid independent fresh-model result")
    if type(fresh.get("prompts")) is not int or fresh["prompts"] != spec["fresh_load_prompts"]:
        raise GradeError("incomplete independent fresh-model inputs")
    if fresh.get("loading_errors") != []:
        raise GradeError("independent fresh-model loading did not complete cleanly")
    if type(fresh.get("all_finite")) is not bool or diff < 0:
        raise GradeError("invalid independent fresh-model numerical summary")
    for key, expected in (("atol", spec["logits_atol"]), ("rtol", spec["logits_rtol"])):
        if finite_number(fresh.get(key), "fresh-load " + key) != expected:
            raise GradeError("fresh-model numerical tolerance differs from the private spec")
    fresh_ok = (fresh.get("status") == "PASS" and fresh.get("tensors_equal") is True
                and type(fresh.get("prompts")) is int and fresh["prompts"] == spec["fresh_load_prompts"]
                and fresh.get("all_finite") is True and fresh.get("loading_errors") == [])
    if not fresh_ok:
        errors.append("independent fresh-model load equivalence failed")
    persisted = 0
    for step in spec["actor_rollout_ids"]:
        required = [checks[("actor", step, "native")]["passed"]]
        if step == spec["final_step"]:
            required += [checks[("actor", step, route)]["passed"] for route in ("periodic_hf", "independent_hf")]
            required.append(fresh_ok)
        persisted += all(required)
    return persisted, {"checks": list(checks.values()), "fresh_load": fresh}, errors


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise GradeError("refusing to replace symlink result")
    temporary = path.with_name(path.name + ".tmp-" + secrets.token_hex(8))
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def grade(*, results: Path, workspace: Path, spec: dict[str, Any],
          prepared: Path | None = None, replay: bool = False,
          saved_provider: Callable[[dict[str, Any], Path, list[dict[str, Any]]], dict[str, Any]] | None = None) -> dict[str, Any]:
    """Check fresh evidence and compare it to independently reread saved tensors.

    The injectable provider exists for CPU contract tests. CLI grading always
    loads the trusted verifier's saved_tensor_reader; capture-side summaries
    are never substituted for its measurements.
    """
    metrics: dict[str, Any] = {"metric_key": "persisted_actor_rollouts", "final_step": 2,
                               "persisted_actor_rollouts": 0, "pre_training_score": 0,
                               "replay": replay, "errors": []}
    try:
        validate_spec(spec)
        metrics["calibration_status"] = spec["calibration"]["status"]
        if not replay:
            report = public_file(workspace, "report.md")
            if not report.stat().st_size or not report.read_text(encoding="utf-8").strip():
                raise GradeError("missing or empty solution report.md")
            metrics["workspace_pins"] = pin_files(workspace, spec.get("pinned_sha256"), "workspace")
            metrics["workspace_python_files"] = source_inventory(workspace, spec)
            if prepared is None:
                raise GradeError("live grading requires the prepared runtime directory")
            metrics["observation_pins"] = pin_files(prepared / "observation", spec.get("observation_sha256"), "observer")
        run_relative = spec.get("run_dir")
        if not isinstance(run_relative, str):
            raise GradeError("missing fixed run directory")
        manifest_path = public_file(results, run_relative + "/run_manifest.json")
        run_dir = manifest_path.parent
        manifest = read_json(manifest_path)
        token = validate_manifest(manifest, spec)
        observations, coverage = load_observations(run_dir, spec, token)
        metrics.update(coverage)
        metrics["run_token"] = token
        metrics["training"] = training_anchors(run_dir, spec, token)
        provider = saved_provider or independent_provider
        runtime_spec = {**spec, "_workspace": str(workspace),
                        "_prepared": str(prepared) if prepared is not None else ""}
        try:
            independent = provider(runtime_spec, run_dir, observations)
        except ValueError as error:
            # The saved reader uses ValueError for absent/malformed artifacts.
            # Runtime/import/device failures retain infrastructure_error below.
            raise GradeError(str(error)) from error
        persisted, saved, errors = saved_checks(independent, spec)
        metrics["persisted_actor_rollouts"] = persisted
        metrics["independent_saved"] = saved
        metrics["errors"].extend(errors)
        if persisted < spec["required_final_score"] or persisted > spec["required_final_score_max"]:
            metrics["errors"].append("the complete actor persistence horizon did not pass")
        metrics["status"] = "graded"
    except GradeError as error:
        metrics["errors"].append(str(error))
        metrics["status"] = "invalid"
    except Exception as error:
        metrics["errors"].append(str(error))
        metrics["status"] = "infrastructure_error"
    passed = not metrics["errors"]
    metrics["passed"] = passed
    return {"passed": passed, "score": float(passed), "metrics": metrics}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path,
                        default=Path(os.environ.get("AUTORLBENCH_RESULTS", "/results")))
    parser.add_argument("--workspace", type=Path,
                        default=Path(os.environ.get("AUTORLBENCH_WORKSPACE", "/workspace")))
    parser.add_argument("--spec", type=Path, default=SPEC_PATH)
    parser.add_argument("--prepared", type=Path,
                        default=Path(os.environ["AUTORLBENCH_PREPARED"]) if os.environ.get("AUTORLBENCH_PREPARED") else None)
    parser.add_argument("--replay", action="store_true",
                        help="author-side evidence replay; does not establish live qualification")
    args = parser.parse_args()
    try:
        result = grade(results=args.results, workspace=args.workspace,
                       prepared=args.prepared, spec=read_json(args.spec), replay=args.replay)
    except (GradeError, OSError, TypeError, KeyError) as error:
        result = {"passed": False, "score": 0.0, "metrics": {
            "status": "unavailable", "errors": [str(error)]}}
    try:
        atomic_json(args.results / "metrics.json", result["metrics"])
        atomic_json(args.results / "result.json", result)
    except (GradeError, OSError, ValueError) as error:
        print(f"cannot write verifier result: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

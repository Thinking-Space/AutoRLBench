"""CPU-only format-scope approval for the standard shell launcher.

Use the bridge's actual boolean/policy reader, not a second truthiness rule.
The CLI only reads config/argv and writes an optional audit receipt; it never
imports a trainer, connects to Ray, or submits a job.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

from slime_bridge.budget_terminal import FROZEN, MODE_ARG, MIGRATION_ARG, EXPECTED_MODE_ENV, FRONTIER_SOURCE, configured_mode, validate_runtime_options, contract as terminal_contract

import yaml

from slime_bridge.outcome import (
    BUDGET_SPLIT_POLICY,
    DISABLED,
    EXPECTED_FORMAT_SCOPE_ENV,
    OutcomeContractError,
    format_failure_training_scope,
)

from slime_bridge.reward_options import MIRROR, MIGRATION as REWARD_MIGRATION, configured_options

FLAG = "polar_format_failure_train_entire_trajectory"


def _submitted_config_path(argv: list[str]) -> Path:
    values = []
    for i, arg in enumerate(argv):
        if arg == "--custom-config-path":
            if i + 1 == len(argv) or argv[i + 1].startswith("--"):
                raise OutcomeContractError("submitted --custom-config-path has no value")
            values.append(argv[i + 1])
        elif arg.startswith("--custom-config-path="):
            values.append(arg.split("=", 1)[1])
        elif arg.split("=", 1)[0] in {
            "--polar-format-failure-train-entire-trajectory", "--" + FLAG,
            "--" + MODE_ARG, "--" + MODE_ARG.replace("_", "-"),
            "--" + MIGRATION_ARG, "--" + MIGRATION_ARG.replace("_", "-"),
            "--" + MIRROR, "--" + MIRROR.replace("_", "-"),
            "--" + REWARD_MIGRATION, "--" + REWARD_MIGRATION.replace("_", "-"),
        }:
            raise OutcomeContractError("format scope is a custom YAML option, not a trainer CLI flag")
    if len(values) != 1 or not values[0]:
        raise OutcomeContractError("submitted args require exactly one --custom-config-path")
    return Path(values[0]).resolve()


def approve_config(
    config_path: str | Path,
    *,
    request: Any = None,
    expected_scope: str | None = None,
    expected_sha256: str | None = None,
    trainer_args: list[str] | None = None,
    runtime_env_json: str | None = None,
) -> dict[str, Any]:
    path = Path(config_path).resolve()
    if trainer_args is not None and _submitted_config_path(trainer_args) != path:
        raise OutcomeContractError("submitted config path differs from the approved rendered YAML")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise OutcomeContractError("rendered YAML changed after format-scope approval")
    # This matches Slime's custom-config mapping overlay into the final args.
    config = yaml.safe_load(raw) or {}
    if not isinstance(config, dict):
        raise OutcomeContractError("Polar custom config must be a YAML mapping")
    policy = config.get("polar_model_failure_policy", DISABLED)
    actual = format_failure_training_scope(policy, config.get(FLAG, False))
    reward_options = configured_options(config)
    budget_mode = configured_mode(SimpleNamespace(**config))
    if budget_mode == FROZEN and trainer_args is not None:
        source_values = []
        for i, arg in enumerate(trainer_args):
            if arg == "--data-source-path":
                source_values.append(trainer_args[i + 1] if i + 1 < len(trainer_args) else None)
            elif arg.startswith("--data-source-path="):
                source_values.append(arg.split("=", 1)[1])
            elif arg.split("=", 1)[0] == "--disable-rollout-global-dataset":
                raise OutcomeContractError("frozen task baseline cannot disable rollout global dataset")
        if source_values != [FRONTIER_SOURCE]:
            raise OutcomeContractError("frozen task baseline requires exactly one submitted Frontier data source")
        effective = {"data_source_path": FRONTIER_SOURCE, "rollout_global_dataset": True, **config}
        validate_runtime_options(SimpleNamespace(**effective))
    # An unset/empty env retains YAML-only configuration, including literal
    # true. A nonempty explicit env request must never be silently ignored.
    requested = None if request is None or request == "" else format_failure_training_scope(BUDGET_SPLIT_POLICY, request)
    if requested is not None and actual != requested:
        raise OutcomeContractError(
            f"requested format-failure scope {requested!r}, but final YAML/args resolve to {actual!r}; "
            f"set {FLAG} explicitly or add its placeholder to the actual custom template"
        )
    if expected_scope is not None and actual != expected_scope:
        raise OutcomeContractError("final YAML/args format scope differs from the approved scope")
    if runtime_env_json is not None:
        runtime_env = json.loads(runtime_env_json)
        if not isinstance(runtime_env, dict) or not isinstance(runtime_env.get("env_vars"), dict):
            raise OutcomeContractError("submitted Ray runtime env must contain env_vars")
        mode_pin = runtime_env["env_vars"].get(EXPECTED_MODE_ENV)
        if (budget_mode == FROZEN or mode_pin is not None) and mode_pin != budget_mode:
            raise OutcomeContractError("submitted runtime budget terminal mode pin is missing or inconsistent")
        if runtime_env["env_vars"].get(EXPECTED_FORMAT_SCOPE_ENV) != actual:
            raise OutcomeContractError("submitted runtime args scope pin is missing or inconsistent")
    return {
        "status": "PASS", "config_path": str(path), "config_sha256": digest,
        "requested_scope": requested, "approved_scope": actual,
        "budget_terminal_advantage_contract": terminal_contract(budget_mode),
        "termination_reward_options_contract": reward_options,
        "yaml_flag_present": FLAG in config,
        "effective_scope_args": {"polar_model_failure_policy": policy, FLAG: actual == "whole_trajectory"},
        "submitted_args_checked": trainer_args is not None,
        "runtime_args_pin_checked": runtime_env_json is not None,
    }


def main() -> None:
    argv = sys.argv[1:]
    separator = argv.index("--") if "--" in argv else len(argv)
    trainer_args = argv[separator + 1:] if separator < len(argv) else None
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--request")
    parser.add_argument("--expected-scope")
    parser.add_argument("--expected-sha256")
    parser.add_argument("--runtime-env-json")
    parser.add_argument("--receipt")
    args = parser.parse_args(argv[:separator])
    if args.mode == "check" and (not args.expected_scope or not args.expected_sha256 or not args.runtime_env_json or not trainer_args):
        parser.error("check requires approved scope/SHA, runtime env and the final trainer args after --")
    try:
        proof = approve_config(args.config, request=args.request,
            expected_scope=args.expected_scope, expected_sha256=args.expected_sha256,
            trainer_args=trainer_args, runtime_env_json=args.runtime_env_json)
        if args.receipt:
            path = Path(args.receipt)
            temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
            temporary.write_text(json.dumps(proof, indent=2) + "\n")
            temporary.replace(path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.exit(2, f"FORMAT_SCOPE_PREFLIGHT_FAILED: {exc}\n")
    if args.mode == "prepare":
        print(proof["approved_scope"], proof["config_sha256"])
    else:
        print("FORMAT_SCOPE_PREFLIGHT_PASS: " + json.dumps(proof, sort_keys=True))


if __name__ == "__main__":
    main()

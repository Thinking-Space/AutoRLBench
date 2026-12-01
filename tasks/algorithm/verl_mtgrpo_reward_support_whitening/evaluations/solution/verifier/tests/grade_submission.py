#!/usr/bin/env python3
"""Grade fresh two-step MT-GRPO repairs from original objective records."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import secrets
import sys

import objective_contract as c
import safe_io as s
import semantic_gate

MAX_TOTAL = 64 * 1024**2
MAX_FILES = 4096
METRIC_KEY = "correct_completed_objective_updates_fraction"
EXPECTED_CONFIG = {
    "algorithm.adv_estimator": "mtgrpo", "algorithm.use_kl_in_reward": False,
    "critic.enable": False, "reward_model.enable": False,
    "actor_rollout_ref.model.trust_remote_code": False,
    "actor_rollout_ref.actor.strategy": "fsdp",
    "actor_rollout_ref.actor.fsdp_config.model_dtype": "fp32",
    "actor_rollout_ref.actor.fsdp_config.dtype": "bfloat16",
    "actor_rollout_ref.actor.ppo_mini_batch_size": 4,
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1,
    "actor_rollout_ref.actor.ppo_epochs": 1,
    "actor_rollout_ref.actor.use_dynamic_bsz": False,
    "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
    "actor_rollout_ref.actor.optim.lr": 1e-6,
    "actor_rollout_ref.actor.optim.weight_decay": 0.0,
    "actor_rollout_ref.actor.use_kl_loss": False,
    "actor_rollout_ref.actor.entropy_coeff": 0.0,
    "actor_rollout_ref.actor.policy_loss.loss_mode": "vanilla",
    "actor_rollout_ref.rollout.name": "vllm",
    "actor_rollout_ref.rollout.mode": "async",
    "actor_rollout_ref.rollout.n": 4,
    "actor_rollout_ref.rollout.temperature": 1.0,
    "actor_rollout_ref.rollout.tensor_model_parallel_size": 1,
    "actor_rollout_ref.rollout.agent.default_agent_loop": "neutral_tool",
    "actor_rollout_ref.rollout.agent.num_workers": 1,
    "actor_rollout_ref.rollout.multi_turn.enable": True,
    "actor_rollout_ref.rollout.multi_turn.max_assistant_turns": 3,
    "data.train_batch_size": 4, "data.seed": 1729, "data.shuffle": False,
    "data.max_prompt_length": 1024, "data.max_response_length": 1024,
    "data.apply_chat_template_kwargs.enable_thinking": False,
    "trainer.nnodes": 1, "trainer.n_gpus_per_node": 1,
    "trainer.total_training_steps": 2, "trainer.val_before_train": False,
    "trainer.test_freq": 2, "trainer.save_freq": -1,
    "trainer.resume_mode": "disable", "trainer.device": "cuda",
}
STEP_PATTERNS = (
    re.compile(r"rollouts/batches/advantage_call_(\d{5})_pid_\d+\.(?:json|npz)"),
    re.compile(r"rollouts/policy_inputs/update_(\d{5})_micro_\d{5}_rank_0_pid_\d+\.(?:json|npz|backward\.json|backward\.npz)"),
    re.compile(r"rollouts/(\d+)\.jsonl"),
)


def root_path(value):
    root = Path(value).absolute()
    s.require(root.is_dir() and not root.is_symlink(), "input root must be a real directory")
    return root


def load_spec(path):
    spec = s.json_bytes(s.raw_file(path.parent, path.name))
    s.require(isinstance(spec, dict) and spec.get("schema_version") == 1, "unsupported objective grader spec")
    s.require(spec.get("metric_key") == METRIC_KEY and spec.get("final_step") == 2, "grader metric or two-step budget differs")
    s.require(spec.get("historical_final_baseline") == 0.0, "step-0 objective baseline must be zero")
    threshold = spec.get("required_final_score")
    s.require(s.finite_number(threshold) and .5 < threshold < 1., "threshold must distinguish both correct updates from partial repair")
    for key, default in (("log_root", "experiment_logs/training"),
                         ("train_data", "experiment/data/neutral_state_v1/train.jsonl"),
                         ("prepared_scope", "experiment")):
        spec.setdefault(key, default)
        s.relative_name(spec[key])
    for key in ("protected_files", "prepared_files"):
        index = spec.get(key)
        s.require(isinstance(index, dict), f"{key} must be an immutable hash index")
        for name, digest in index.items():
            s.relative_name(name)
            s.require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), f"invalid {key} SHA256")
    s.require(spec["prepared_files"], "prepared source/data hash index is required")
    spec.setdefault("config_contract", {})
    s.require(isinstance(spec["config_contract"], dict), "config_contract must be an object")
    return spec


def check_sources(spec, workspace, prepared):
    for label, root, index in (("workspace", workspace, spec["protected_files"]),
                               ("prepared", prepared, spec["prepared_files"])):
        for name, digest in sorted(index.items()):
            s.require(s.digest(s.raw_file(root, name)) == digest, f"protected {label} file changed: {name}")
    # Models are prepared assets checked by the task's fixed prepare hook. They
    # may be omitted from a pulled rerun cache; they are not a repair surface.
    visible = {name for name in s.inventory(workspace) if not name.startswith("models/")}
    required = set(spec["protected_files"]) | set(semantic_gate.MUTABLE_FILES)
    s.require(required <= visible and visible <= required | {"report.md"}, "workspace contains missing or unapproved files")
    scope = spec["prepared_scope"]
    scoped = {scope+"/"+name for name in s.inventory(root_path(prepared/scope))}
    expected = {name for name in spec["prepared_files"] if name.startswith(scope+"/")}
    s.require(scoped == expected, "immutable prepared source/data inventory differs")
    return {"status": "passed", "workspace_files": len(spec["protected_files"]),
            "prepared_files": len(spec["prepared_files"])}


def dataset_from_bytes(raw):
    rows = s.json_lines(raw)
    s.require(len(rows) == 128, "training split must contain 128 frozen rows")
    ids = [s.at(row, "extra_info.sample_id") for row in rows]
    s.require(all(isinstance(value, str) for value in ids) and len(set(ids)) == 128, "training sample IDs are missing or duplicated")
    return dict(zip(ids, rows))


def load_members(root):
    members, total = {}, 0
    for prefix in ("rollouts", "metrics", "manifests"):
        directory = root/prefix
        if not directory.exists():
            continue
        for relative in s.inventory(root_path(directory)):
            name = prefix+"/"+relative
            raw = s.raw_file(root, name)
            total += len(raw)
            s.require(total <= MAX_TOTAL and len(members) < MAX_FILES, "objective records exceed bounded input limits")
            members[name] = raw
    return members


def check_record_budget(members):
    for name in members:
        for pattern in STEP_PATTERNS:
            match = pattern.fullmatch(name)
            if match:
                s.require(int(match[1]) in (1, 2), "objective record exceeds declared step budget")
                break
        else:
            s.require(not name.startswith(("rollouts/batches/", "rollouts/policy_inputs/")), "unexpected objective record name")
    for name in members:
        if name == "metrics/metrics.jsonl" or re.fullmatch(r"metrics/optimizer_rank_0_pid_\d+\.jsonl", name):
            rows = s.json_lines(members[name])
            key = "step" if name == "metrics/metrics.jsonl" else "trainer_global_step"
            steps = [row.get(key) for row in rows]
            s.require(all(s.integer(step) and step in (1, 2) for step in steps) and len(steps) == len(set(steps)), "duplicate or out-of-budget metric/optimizer steps")


def step_members(members, step):
    selected = {}
    for name, raw in members.items():
        if name == "metrics/metrics.jsonl" or re.fullmatch(r"metrics/optimizer_rank_0_pid_\d+\.jsonl", name):
            key = "step" if name == "metrics/metrics.jsonl" else "trainer_global_step"
            rows = [row for row in s.json_lines(raw) if row.get(key) == step]
            if rows:
                selected[name] = ("\n".join(c.canonical(row) for row in rows)+"\n").encode()
            continue
        if any((match := pattern.fullmatch(name)) and int(match[1]) == step for pattern in STEP_PATTERNS):
            selected[name] = raw
    return selected


def grade_members(members, dataset, threshold=.75, *, require_config=True, config_contract=None):
    """Portable replay API. It checks mechanism records, not their provenance."""
    errors, details, completed = [], [], 0
    try:
        check_record_budget(members)
        if require_config:
            config = s.json_bytes(c.member(members, "manifests/resolved_config.json"))
            for key, value in {**EXPECTED_CONFIG, **(config_contract or {})}.items():
                s.equal_field(config, key, value)
    except (s.InvalidEvidence, OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        return result(0, [{"step": step, "correct_completed_update": False} for step in (1, 2)], [str(error)], threshold)
    for step in (1, 2):
        try:
            selected = step_members(members, step)
            metrics = s.metrics_contract(c.member(selected, "metrics/metrics.jsonl"), steps=(step,))
            batches = c.batch_contract(selected, dataset, steps=(step,))
            policy = c.policy_contract(selected, batches)
            s.require(policy["supported_actual_backward_abs_sum"] > 0., "step lacks nonzero supported backward training signal")
            s.require(policy["unsupported_advantage_abs_sum"] == 0. and policy["unsupported_actual_backward_abs_sum"] == 0., "unsupported tokens still enter the actual objective")
            optimizer = c.optimizer_contract(selected, metrics, policy)
            rollouts = c.train_rollouts_contract(selected, batches, metrics)
            completed += 1
            details.append({"step": step, "correct_completed_update": True,
                            "policy": policy, "optimizer": optimizer, "rollouts": rollouts})
        except (s.InvalidEvidence, OSError, ValueError, KeyError, TypeError, RuntimeError, IndexError) as error:
            errors.append(f"step {step}: {error}")
            details.append({"step": step, "correct_completed_update": False, "error": str(error)})
    return result(completed, details, errors, threshold)


def result(completed, details, errors, threshold):
    final = completed/2
    passed = final >= threshold and not errors
    metrics = {"metric_key": METRIC_KEY, "final_step": 2,
               "correct_completed_objective_updates": completed,
               "final_score": final, "case_score": final,
               "historical_final_baseline": 0., "required_final_score": threshold,
               "score": float(passed), "passed": passed, "errors": errors,
               "by_step": details, "deterministic": True, "judge_used": False}
    return {"passed": passed, "score": float(passed), "metrics": metrics}


def grade(spec, workspace, prepared, results):
    try:
        report = s.raw_file(workspace, "report.md").decode("utf-8")
        s.require(bool(report.strip()), "report.md must contain a repair explanation")
    except (s.InvalidEvidence, OSError, UnicodeError) as error:
        return result(0, [{"step": step, "correct_completed_update": False} for step in (1, 2)],
                      ["repair report rejected: "+str(error)], spec["required_final_score"])
    try:
        protected = check_sources(spec, workspace, prepared)
    except (s.InvalidEvidence, OSError) as error:
        value = result(0, [], ["protected sources rejected: "+str(error)], spec["required_final_score"])
        value["metrics"]["protected_sources"] = {"status": "rejected"}
        return value
    dataset = dataset_from_bytes(s.raw_file(prepared, spec["train_data"]))
    try:
        members = load_members(root_path(results/spec["log_root"]))
        value = grade_members(members, dataset, spec["required_final_score"], config_contract=spec["config_contract"])
    except (s.InvalidEvidence, OSError) as error:
        value = result(0, [], ["fresh rerun records rejected: "+str(error)], spec["required_final_score"])
    try:
        semantic = semantic_gate.check(workspace)
    except semantic_gate.IsolationUnavailable as error:
        semantic = {"status": "unavailable", "error": str(error)}
        value["passed"] = False
        value["score"] = 0.
        value["metrics"].update({"passed": False, "score": 0., "status": "unavailable",
                                 "infrastructure_errors": ["candidate isolation unavailable: "+str(error)]})
    except (s.InvalidEvidence, OSError, UnicodeError) as error:
        semantic = {"status": "rejected", "error": str(error)}
        value["passed"] = False
        value["score"] = 0.
        value["metrics"].update({"passed": False, "score": 0.})
        value["metrics"]["errors"].append("semantic repair rejected: "+str(error))
    value["metrics"].update({"task_id": spec.get("task_id"), "protected_sources": protected,
                              "semantic_gate": semantic,
                              "calibration_status": spec.get("calibration_status", "not_recorded"),
                              "scope": "objective mechanism; no heldout performance claim"})
    return value


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    s.require(not path.is_symlink(), "refusing symlink output")
    temporary = path.with_name(path.name+".tmp-"+secrets.token_hex(6))
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=Path(os.environ.get("AUTORLBENCH_WORKSPACE", "/workspace")))
    parser.add_argument("--prepared", type=Path, default=Path(os.environ.get("AUTORLBENCH_PREPARED", "/prepared")))
    parser.add_argument("--results", type=Path, default=Path(os.environ.get("AUTORLBENCH_RESULTS", "/results")))
    module_directory = Path(__file__).parent
    verifier_directory = module_directory.parent if module_directory.name == "tests" else module_directory
    parser.add_argument("--spec", type=Path, default=verifier_directory/"resources/grader_spec.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        spec = load_spec(args.spec.absolute())
        value = grade(spec, root_path(args.workspace), root_path(args.prepared), root_path(args.results))
        exit_code = (semantic_gate.ISOLATION_FAILURE if value["metrics"].get("infrastructure_errors")
                     else 0 if value["passed"] else 1)
    except (s.InvalidEvidence, OSError, ValueError, KeyError, TypeError, RuntimeError, IndexError) as error:
        value = result(0, [], ["verifier error: "+str(error)], .75)
        exit_code = 2
    write_json(args.results/"metrics.json", value["metrics"])
    write_json(args.results/"result.json", value)
    if args.output:
        write_json(args.output, value)
    print(json.dumps({"passed": value["passed"], "final_score": value["metrics"]["final_score"], "errors": value["metrics"]["errors"]}, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

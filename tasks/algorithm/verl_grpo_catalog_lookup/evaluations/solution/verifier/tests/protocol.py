"""Compare the resolved experiment protocol emitted by the native veRL TaskRunner."""

import ast
from pathlib import PurePosixPath
import re


# These settings define the data, objective, sampling, optimizer updates and
# observations used to calibrate the score. Worker implementations, including
# all numerical settings on the reference worker, are free to change.
SETTINGS = {
    "algorithm": "adv_estimator norm_adv_by_std_in_grpo use_kl_in_reward use_pf_ppo",
    "algorithm.rollout_correction": "bypass_mode rollout_is rollout_rs use_policy_gradient",
    "critic": "enable",
    "reward_model": "enable reward_manager",
    "custom_reward_function": "name",
    "data": ("seed shuffle validation_shuffle train_batch_size val_batch_size train_max_samples "
             "val_max_samples max_prompt_length max_response_length truncation filter_overlong_prompts "
             "apply_chat_template_kwargs"),
    "actor_rollout_ref.actor": ("ppo_epochs ppo_mini_batch_size ppo_micro_batch_size_per_gpu shuffle "
                                "loss_agg_mode use_kl_loss kl_loss_type kl_loss_coef entropy_coeff "
                                "grad_clip clip_ratio clip_ratio_low clip_ratio_high"),
    "actor_rollout_ref.actor.policy_loss": "loss_mode",
    "actor_rollout_ref.actor.optim": ("optimizer lr betas weight_decay lr_scheduler_type lr_warmup_steps "
                                      "lr_warmup_steps_ratio min_lr_ratio override_optimizer_config"),
    "actor_rollout_ref.rollout": "n do_sample temperature top_k top_p ignore_eos prompt_length response_length",
    "actor_rollout_ref.rollout.val_kwargs": "n do_sample temperature top_k top_p",
    "actor_rollout_ref.rollout.engine_kwargs.vllm": "seed generation_config",
    "trainer": ("nnodes n_gpus_per_node total_training_steps total_epochs balance_batch val_only "
                "val_before_train test_freq save_freq resume_mode"),
}

COLOR = re.compile(r"\x1b\[[;\d]*m")
WORKER = re.compile(r"^(\((?:Tool)?TaskRunner pid=\d+[^)]*\)) (.*)$")


def resolved_config(lines):
    """Read one worker's pprint output, preserving wrapped strings and skipping other Ray logs."""
    worker = None
    block = []
    size = 0
    for raw in lines:
        line = COLOR.sub("", raw.rstrip("\r\n"))
        match = WORKER.match(line)
        prefix, body = match.groups() if match else ("", line)
        if worker is None and body.startswith("TaskRunner hostname:"):
            worker = prefix
        if prefix != worker or (not block and not body.lstrip().startswith("{")):
            continue
        block.append(body)
        size += len(body) + 1
        if size > 1024 * 1024:
            raise ValueError("resolved training configuration exceeds the expected log size")
        if body.rstrip().endswith("}"):
            try:
                config = ast.literal_eval("\n".join(block))
            except SyntaxError:  # A nested dictionary can end before the whole configuration.
                continue
            if isinstance(config, dict) and "trainer" in config:
                return config
            raise ValueError("invalid resolved training configuration")
    raise ValueError("incomplete resolved training configuration in the native training log")


def _path(value):
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if not isinstance(value, str) or not value or ".." in PurePosixPath(value).parts:
        raise ValueError("invalid experiment input or output path")
    return PurePosixPath(value)


def experiment_protocol(log):
    with log.open(encoding="utf-8", errors="replace") as stream:
        config = resolved_config(stream)
    protocol = {}
    for section, fields in SETTINGS.items():
        node = config
        for part in section.split("."):
            node = node[part]
        for field in fields.split():
            protocol[f"{section}.{field}"] = node[field]
    protocol["trainer.logger"] = sorted(config["trainer"]["logger"])

    reward = _path(config["custom_reward_function"]["path"])
    if reward.parts[-2:] != ("recipe", "score.py"):
        raise ValueError("unexpected reward function path")
    workspace = reward.parents[1]
    for key, name in (("train_files", "train.parquet"), ("val_files", "heldout.parquet")):
        if _path(config["data"][key]) != workspace / "data" / name:
            raise ValueError(f"unexpected split in data.{key}")
    model = _path(config["actor_rollout_ref"]["model"]["path"])
    # The collection launcher stages the same pinned files beside its workspace.
    if model not in (workspace / "models/Qwen3-1.7B", workspace.parent / "model"):
        raise ValueError("unexpected checkpoint path")
    rollout = _path(config["trainer"]["rollout_data_dir"])
    validation = _path(config["trainer"]["validation_data_dir"])
    if rollout.parts[-2:] != ("training", "rollouts") or validation != rollout.parent / "validation":
        raise ValueError("unexpected rollout or validation output path")
    return protocol


def verify_protocol(log, expected):
    observed = experiment_protocol(log)
    if observed.keys() != expected.keys():
        raise ValueError("incomplete experiment protocol in the grading specification")
    for key, value in expected.items():
        if observed[key] != value:
            raise ValueError(f"declared experiment setting changed: {key}")

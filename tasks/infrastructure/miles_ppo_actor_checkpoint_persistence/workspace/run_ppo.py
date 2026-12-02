#!/usr/bin/env python3
"""Offline entry point for the pinned four-GPU PPO experiment.

Run in a dedicated container: the upstream launcher owns its Ray processes.
Model/data downloads happen in environment/prepare.sh.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import socket
import stat
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parent
IMAGE_DIGEST = "sha256:8d2eb1fe292a4e381915734b7854213002ca9bae6b50efab1bd8cc75cad14a8b"
MEGATRON_REVISION = "f148a32b4385b758b66a77c9c3ad1641f1295d4b"


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def setup_environment() -> Path:
    megatron = Path(os.environ["AUTORLBENCH_PREPARED"]) / "pysite"
    if (megatron / "SOURCE_REVISION").read_text().strip() != MEGATRON_REVISION:
        raise RuntimeError("Unexpected Megatron source revision")
    os.environ.update({
        "PYTHONPATH": f"{WORKSPACE}:{megatron}:{os.environ.get('PYTHONPATH', '')}",
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "WANDB_MODE": "offline", "WANDB_DISABLE_CODE": "true",
        "RAY_USAGE_STATS_ENABLED": "0", "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "MILES_SCRIPT_EXTERNAL_RAY": "0",
        "MILES_SCRIPT_ENABLE_RAY_SUBMIT": "1", "MASTER_ADDR": "127.0.0.1",
    })
    for key in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN", "RAY_ADDRESS",
                "http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY",
                "ALL_PROXY", "WANDB_API_KEY"):
        os.environ.pop(key, None)
    sys.path[:0] = [str(WORKSPACE), str(megatron)]
    return megatron


def convert_if_needed(command_utils, megatron: Path) -> None:
    model_root = WORKSPACE / "assets"
    model = model_root / "Qwen3-4B"
    if not (model / "config.json").is_file():
        raise RuntimeError("Run prepare.sh to stage the pinned model")
    converted = model_root / "Qwen3-4B_torch_dist"
    complete = converted / ".complete"
    if complete.is_file():
        if json.loads(complete.read_text()) != {
            "image_digest": IMAGE_DIGEST, "megatron_revision": MEGATRON_REVISION,
            "model_revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        }:
            raise RuntimeError("Converted checkpoint provenance differs")
        if (converted / "latest_checkpointed_iteration.txt").read_text().strip() != "release":
            raise RuntimeError("Converted checkpoint is incomplete")
        return
    if converted.exists():
        raise RuntimeError("Incomplete conversion exists; inspect it before retrying")
    command_utils.convert_checkpoint(
        model_name="Qwen3-4B", megatron_model_type="qwen3-4B", num_gpus_per_node=4,
        dir_dst=str(model_root), hf_checkpoint=str(model), megatron_path=str(megatron),
        extra_args="--no-gradient-accumulation-fusion",
    )
    if (converted / "latest_checkpointed_iteration.txt").read_text().strip() != "release":
        raise RuntimeError("Conversion did not publish a release checkpoint")
    write_json(complete, {"image_digest": IMAGE_DIGEST, "megatron_revision": MEGATRON_REVISION,
                          "model_revision": "1cfa9a7208912126459214e8b04321603b3df60c"})


def create_ray_tmpdir() -> Path:
    root = Path(tempfile.mkdtemp(prefix="ppo_", dir="/tmp"))
    probe = root / "ray/session_2026-11-30_00-00-00_999999_9999999/sockets/plasma_store"
    probe.parent.mkdir(parents=True)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.bind(str(probe))
    finally:
        shutil.rmtree(root / "ray")
    return root


def finalize_export_logs(run_dir: Path) -> dict:
    """Omit diagnostic links without reading their targets or changing model artifacts."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    omissions = []

    def visit(parent: int, name: str, relative: str) -> None:
        mode = os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            target = os.readlink(name, dir_fd=parent)
            os.unlink(name, dir_fd=parent)
            omissions.append({"path": relative, "target": target,
                              "reason": "diagnostic symlink omitted from artifact export"})
        elif stat.S_ISDIR(mode):
            child = os.open(name, flags, dir_fd=parent)
            try:
                for entry in sorted(os.listdir(child)):
                    visit(child, entry, relative + "/" + entry)
            finally:
                os.close(child)

    # Descriptor-relative operations and O_NOFOLLOW keep an external or dangling
    # W&B link from turning diagnostic collection into a read outside this run.
    root = os.open(run_dir, flags)
    try:
        for name in ("wandb", "ray_logs"):
            try:
                os.stat(name, dir_fd=root, follow_symlinks=False)
            except FileNotFoundError:
                continue
            visit(root, name, name)
        receipt = {"schema": "autorlbench-log-export-omissions-v1",
                   "scope": ["wandb", "ray_logs"], "omitted_symlinks": omissions}
        descriptor = os.open("log_export_omissions.json",
                             os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=root)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2)
            stream.write("\n")
        return receipt
    finally:
        os.close(root)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--rollout-seed", type=int, default=42)
    args = parser.parse_args()
    megatron = setup_environment()
    import torch

    if args.prepare_only and torch.cuda.device_count() < 4:
        print("No four-GPU allocation during prepare; conversion deferred to offline rerun.")
        return 0
    if torch.cuda.device_count() != 4:
        raise RuntimeError(f"Expected four visible GPUs, found {torch.cuda.device_count()}")
    from examples.ppo import run_qwen3_4b_ppo as recipe

    convert_if_needed(recipe.U, megatron)
    if args.prepare_only:
        return 0
    output = Path(os.environ.get("PPO_OUTPUT_DIR", str(WORKSPACE / "outputs"))).resolve()
    run_id = "ppo-seed1234" if args.seed == 1234 else f"ppo-seed{args.seed}"
    run_dir = output / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    record = {"started_at_utc": utc(), "seed": args.seed, "rollout_seed": args.rollout_seed,
              "requested_image_digest": IMAGE_DIGEST, "megatron_revision": MEGATRON_REVISION,
              "python": sys.version, "python_executable": sys.executable,
              "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "training_attention_backend": "fused", "run_dir": str(run_dir),
              "package_versions": {name: importlib.metadata.version(name) for name in
                                   ("torch", "sglang", "ray", "transformers", "mbridge", "transformer-engine")}}
    ray_tmpdir = create_ray_tmpdir()
    os.environ["RAY_TMPDIR"] = str(ray_tmpdir)
    original_cpu = recipe.U.exec_command_cpu

    def exec_with_limits(command, *positional, **options):
        if "ray start --head " in command:
            command += " --num-cpus 32 --object-store-memory 4294967296"
            write_json(run_dir / "ray_start_command.json", {"command": command})
        return original_cpu(command, *positional, **options)

    recipe.U.exec_command_cpu = exec_with_limits
    original_train = recipe.U.execute_train

    def execute_with_evidence(**kwargs):
        environment = dict(kwargs.get("extra_env_vars") or {})
        environment.update({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                            "TRANSFORMERS_OFFLINE": "1", "WANDB_MODE": "offline",
                            "WANDB_DISABLE_CODE": "true", "RAY_USAGE_STATS_ENABLED": "0"})
        kwargs["extra_env_vars"] = environment
        kwargs["job_lifetime"] = "launcher"
        write_json(run_dir / "execute_train_call.json", kwargs)
        return original_train(**kwargs)

    recipe.U.execute_train = execute_with_evidence
    write_json(run_dir / "runtime_started.json", record)
    try:
        recipe.execute(recipe.ScriptArgs(
            run_id=run_id, model_name="Qwen3-4B", megatron_model_type="qwen3-4B",
            num_gpus_per_node=4, num_nodes=1, data_dir=str(WORKSPACE / "assets"),
            model_dir=str(WORKSPACE / "assets"), output_dir=str(output), megatron_path=str(megatron),
            extra_args=(f"--num-rollout 3 --save-interval 1 --seed {args.seed} "
                        f"--rollout-seed {args.rollout_seed} --no-gradient-accumulation-fusion "
                        "--attention-backend fused --use-wandb --wandb-mode offline "
                        f"--wandb-project ppo-experiment --wandb-group {run_id} "
                        f"--wandb-dir {run_dir / 'wandb'} --disable-wandb-random-suffix"),
        ))
        record.update(status="recipe_returned", exit_status=0)
        return 0
    except BaseException:
        record.update(status="failed", exit_status=1, error=traceback.format_exc())
        traceback.print_exc()
        return 1
    finally:
        try:
            # The launcher-owned training call stops Ray before returning. Keep
            # regular diagnostic bytes, then omit links only in this run's logs.
            for session in sorted((ray_tmpdir / "ray").glob("session_*")):
                logs = session / "logs"
                if not session.is_symlink() and not logs.is_symlink() and logs.is_dir():
                    shutil.copytree(logs, run_dir / "ray_logs" / session.name, symlinks=True)
            finalize_export_logs(run_dir)
        finally:
            record["ended_at_utc"] = utc()
            write_json(run_dir / "runtime_finished.json", record)


if __name__ == "__main__":
    raise SystemExit(main())

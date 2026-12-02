#!/usr/bin/env python3
"""Run the declared short experiment with read-only model observations.

This public runtime helper is staged by prepare. It does not contain grading
thresholds or a repair. Its Ray driver records trained tensors before offload;
the separate verifier reads the resulting checkpoint files after training.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import secrets
import shlex
import sys
import traceback
from datetime import datetime, timezone


def write_new(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--rollout-seed", type=int, default=42)
    args = parser.parse_args()
    if (args.seed, args.rollout_seed) != (1234, 42):
        raise ValueError("The recorded experiment uses seed 1234 and rollout seed 42")
    workspace = Path(os.environ["AUTORLBENCH_WORKSPACE"]).resolve()
    prepared = Path(os.environ["AUTORLBENCH_PREPARED"]).resolve()
    output = Path(os.environ["PPO_OUTPUT_DIR"]).resolve()
    observer = Path(__file__).resolve().parent
    run_dir = output / "ppo-seed1234"
    if run_dir.exists():
        raise FileExistsError("Fresh output required: " + str(run_dir))
    token = secrets.token_hex(16)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(observer.glob("*.py"))}
    record = {
        "schema": "autorlbench-observed-run-v1", "run_token": token,
        "seed": args.seed, "rollout_seed": args.rollout_seed,
        "final_rollout_id": 2, "observer_hashes": hashes,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    os.environ.update({
        "MODEL_OBSERVATION_RUN_DIR": str(run_dir),
        "MODEL_OBSERVATION_TOKEN": token,
        "MODEL_OBSERVATION_WORKSPACE": str(workspace),
    })
    sys.path[:0] = [str(observer), str(workspace), str(prepared / "pysite")]
    os.chdir(workspace)
    spec = importlib.util.spec_from_file_location("experiment_entry", workspace / "run_ppo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Import the launcher only after establishing the same sources run_ppo uses.
    from examples.ppo import run_qwen3_4b_ppo as recipe

    original_execute = recipe.U.execute_train

    def observed_execute(**kwargs):
        environment = dict(kwargs.get("extra_env_vars") or {})
        environment.update({
            "MODEL_OBSERVATION_RUN_DIR": str(run_dir),
            "MODEL_OBSERVATION_TOKEN": token,
            "MODEL_OBSERVATION_WORKSPACE": str(workspace),
            "PYTHONPATH": ":".join((str(observer), str(workspace), str(prepared / "pysite"))),
        })
        kwargs["extra_env_vars"] = environment
        kwargs["train_script"] = str(observer / "training_driver.py")
        kwargs["train_args"] += " --save-hf " + shlex.quote(str(run_dir / "periodic_hf_step_{rollout_id}"))
        return original_execute(**kwargs)

    recipe.U.execute_train = observed_execute
    exit_status = 1
    try:
        sys.argv = [str(workspace / "run_ppo.py"), "--seed", "1234", "--rollout-seed", "42"]
        exit_status = module.main()
        return exit_status
    except BaseException:
        record["error"] = traceback.format_exc()
        raise
    finally:
        record["exit_status"] = exit_status
        record["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_new(run_dir / "run_manifest.json", record)


if __name__ == "__main__":
    raise SystemExit(main())

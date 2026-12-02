#!/usr/bin/env python3
"""Run the training entry point with model observation and a final HF export."""

import json
import importlib.util
import os
import re
import runpy
import sys
from pathlib import Path


def _observation_pythonpath(directory: Path, existing: str | None) -> str:
    entries = [str(directory), *(existing or "").split(os.pathsep)]
    return os.pathsep.join(dict.fromkeys(entry for entry in entries if entry))


def _configure_observation_imports() -> Path:
    directory = Path(__file__).resolve().parent
    sys.path[:] = [str(directory), *(entry for entry in sys.path if entry != str(directory))]
    os.environ["PYTHONPATH"] = _observation_pythonpath(directory, os.environ.get("PYTHONPATH"))
    for name in ("model_observer", "tensor_fingerprints", "qwen_converter"):
        spec = importlib.util.find_spec(name)
        expected = directory / (name + ".py")
        if spec is None or spec.origin is None or Path(spec.origin).resolve() != expected:
            raise RuntimeError(f"Observation module resolves outside its staged directory: {name}")
    return directory


def main() -> None:
    observer = _configure_observation_imports()
    from miles.ray.rollout.eval_dispatch import EvalDispatcher
    from miles.ray.specs import train as specs
    from miles.ray.train.group import TrainerController

    run = Path(os.environ["MODEL_OBSERVATION_RUN_DIR"]).resolve(strict=True)
    workspace = Path(os.environ["MODEL_OBSERVATION_WORKSPACE"]).resolve(strict=True)
    token = os.environ["MODEL_OBSERVATION_TOKEN"]
    if re.fullmatch(r"[0-9a-f]{32}", token) is None:
        raise ValueError("MODEL_OBSERVATION_TOKEN must contain 32 lowercase hexadecimal characters")
    original_trainer_env = specs.compute_trainer_env_vars

    def observed_trainer_env(*args, **kwargs):
        environment = dict(original_trainer_env(*args, **kwargs))
        environment["PYTHONPATH"] = _observation_pythonpath(
            observer, environment.get("PYTHONPATH", os.environ.get("PYTHONPATH"))
        )
        return environment

    specs.compute_trainer_env_vars = observed_trainer_env
    specs._TRAINER_ACTOR_CLASSES["megatron"] = "model_observer.ObservedMegatronTrainRayActor"
    original_dispose = TrainerController.dispose

    async def dispose_with_export(controller):
        if controller._role == "actor":
            destination = str(run / "independent_hf_step_2")
            print("INDEPENDENT_EXPORT_BEGIN", destination, flush=True)
            dispatcher = EvalDispatcher(controller.args, controller, None)
            seconds = await dispatcher._export(2, destination)
            with (run / "independent_export_call.json").open("x", encoding="utf-8") as stream:
                json.dump({
                    "schema": "autorlbench-independent-export-v1",
                    "run_token": token,
                    "rollout_id": 2,
                    "destination": destination,
                    "seconds": seconds,
                }, stream, indent=2, sort_keys=True)
                stream.write("\n")
            print("INDEPENDENT_EXPORT_COMPLETED", flush=True)
        return await original_dispose(controller)

    TrainerController.dispose = dispose_with_export
    sys.argv[0] = str(workspace / "train.py")
    with (run / "train_argv.json").open("x", encoding="utf-8") as stream:
        json.dump({"run_token": token, "argv": sys.argv}, stream, indent=2, sort_keys=True)
        stream.write("\n")
    runpy.run_path(sys.argv[0], run_name="__main__")
    print("OBSERVED_TRAIN_RETURNED", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Freeze public runtime/source/asset pins after an explicitly reviewed edit."""
import hashlib
import json
from pathlib import Path


def main():
    repo = Path(__file__).resolve().parents[7]
    task = repo / "tasks/infrastructure/miles_ppo_actor_checkpoint_persistence"
    workspace = task / "workspace"
    spec_path = task / "evaluations/solution/verifier/resources/grader_spec.json"
    spec = json.loads(spec_path.read_text())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    python_files = sorted(p.relative_to(workspace).as_posix() for p in workspace.rglob("*.py")
                          if p.relative_to(workspace).parts[0] not in {"assets", "outputs"}
                          and "tests" not in p.relative_to(workspace).parts
                          and "__pycache__" not in p.parts)
    allowed_repairs = {"miles/backends/megatron_utils/actor.py", "train.py"}
    pins = {relative: sha(workspace / relative) for relative in python_files if relative not in allowed_repairs}
    pins["run.sh"] = sha(workspace / "run.sh")
    spec["pinned_sha256"] = pins
    spec["workspace_python_files"] = python_files
    spec["observation_sha256"] = {p.name: sha(p) for p in sorted((task / "environment/observation").glob("*.py"))}
    manifest = json.loads((task / "environment/asset_manifest.json").read_text())
    spec["asset_pins"] = [{"directory": a["directory"], **f} for a in manifest["assets"] for f in a["files"]]
    spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"source_pins": len(pins), "python_inventory": len(python_files),
                      "observer_pins": len(spec["observation_sha256"]), "asset_pins": len(spec["asset_pins"])}))


if __name__ == "__main__":
    main()

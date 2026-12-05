"""Grade the harness rerun of the paraphrase GRPO experiment.

The score is recomputed here from the per-sentence rows found in the rerun's experiment_logs
for the final step; the aggregate numbers in the logs are only cross-checked. The run counts
only when the evaluation protocol (launcher, trainer entry point, evaluator, data construction,
dataset, held-out file, model files) is byte-identical to the pinned copies and the training
manifest shows the protocol's training sentences.

The sha256 pins cover the submitted workspace; they do not attest that the rerun process itself
left the evaluator or its output untouched (see ../README.md, "Not defended").
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

SPEC_PATH = Path(__file__).resolve().parents[1] / "resources" / "grader_spec.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(path: Path):
    if not path.exists():
        return []
    out = []
    try:
        # split on "\n" only: records are written with ensure_ascii=False, so U+0085 / U+2028 / U+2029
        # may appear inside strings and must not be treated as record separators
        lines = path.read_text(encoding="utf-8").split("\n")
    except (OSError, ValueError):
        return []
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        out.append(row if isinstance(row, dict) else {"_malformed": True})
    return out


_ALWAYS_SHADOWING = {
    "sitecustomize", "usercustomize", "torch", "transformers", "tokenizers", "safetensors",
    "huggingface_hub", "numpy", "accelerate", "datasets", "regex", "yaml", "tqdm", "packaging",
    "filelock", "requests", "fsspec", "typing_extensions", "kernels", "sklearn", "scipy",
    "PIL", "tensorflow", "flax", "jax", "torchvision", "torchaudio", "sentencepiece",
}


def _importable_names(workspace: Path) -> set:
    """Top-level names of standard-library modules and installed regular packages / modules."""
    names = set(_ALWAYS_SHADOWING) | set(getattr(sys, "stdlib_module_names", ()))
    roots = [Path(p) for p in sys.path if p]
    roots += [Path(p) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    prepared = os.environ.get("AUTORLBENCH_PREPARED", "")
    if prepared:
        roots.append(Path(prepared) / "pysite")
    for root in roots:
        try:
            root = root.resolve()
            if root == workspace or workspace in root.parents or not root.is_dir():
                continue
            for entry in root.iterdir():
                n = entry.name
                if n.startswith(".") or n == "__pycache__":
                    continue
                if entry.is_dir():
                    if (entry / "__init__.py").is_file():  # regular packages only
                        names.add(n)
                elif entry.suffix in (".py", ".so"):
                    names.add(n.split(".")[0])
        except OSError:
            continue
    return names - {"test", "tests"}  # scratch names an honest check script may use


def workspace_integrity(workspace: Path, spec: dict):
    """Pinned bytes, closed scorer-model directories, and no shadowed imports."""
    workspace = workspace.resolve()
    pinned = {}
    for rel, want in spec["pinned_sha256"].items():
        p = workspace / rel
        try:
            pinned[rel] = p.is_file() and not p.is_symlink() and sha256(p) == want
        except OSError:
            pinned[rel] = False
    # Model directories must hold exactly the pinned loadable files (an added weight file in
    # another format could be loaded in preference to the pinned one).
    closed = {}
    for rel in spec["closed_dirs"]:
        d = workspace / rel
        want = {k[len(rel) + 1:] for k in spec["pinned_sha256"] if k.startswith(rel + "/")}
        try:
            have = {p.name for p in d.iterdir()
                    if not p.is_dir() and p.suffix.lower() in spec["model_file_suffixes"]}
        except OSError:
            have = {"<unreadable>"}
        closed[rel] = sorted(have ^ want)
    # The training process (which also runs the in-training evaluations) has the workspace root and
    # src/ on its import path: a module placed there under the name of a standard-library or
    # installed package would replace it. The final, graded evaluation is launched with only the
    # prepared site on its path (python3 -P -s), so this check is defence in depth.
    importable = _importable_names(workspace)
    shadows = []
    for rel in spec["import_roots"]:
        d = workspace / rel
        if not d.is_dir():
            shadows.append(f"{rel}:<missing>")
            continue
        for entry in d.iterdir():
            if entry.name == "__pycache__" or entry.name.startswith("."):
                continue  # never importable as a top-level module
            stem = entry.name.split(".")[0]
            if entry.is_dir():
                # Only a regular package can take precedence over a later sys.path entry; a directory
                # without __init__ is at most a namespace portion and shadows nothing.
                try:
                    is_module = any(c.name.split(".")[0] == "__init__" and c.suffix in (".py", ".pyc", ".so")
                                    for c in entry.iterdir())
                except OSError:
                    is_module = True  # unreadable: fail closed
            else:
                is_module = entry.suffix in (".py", ".pyc", ".so")
            if entry.name in spec["original_entries"].get(rel, []):
                continue  # shipped with the task (the vendored trainer shadows its own metadata copy)
            if is_module and stem in importable:
                shadows.append(f"{rel or '.'}/{entry.name}")
    ok = all(pinned.values()) and not any(closed.values()) and not shadows
    return ok, {"pinned": pinned, "closed_dir_drift": closed, "shadowed_imports": sorted(shadows)}


def recompute(rows, heldout, spec):
    t = spec["thresholds"]
    p_max, tau = float(t["p_ai_success"]), float(t["tau_sim"])
    c_ppl, d_ppl = float(t["c_ppl"]), float(t["d_ppl"])
    lo, hi = float(t["len_lo"]), float(t["len_hi"])
    wins = 0
    finite = True
    for r in rows:
        try:
            vals = [float(r[k]) for k in ("p_chatgpt", "sim", "len_ratio", "log_ppl", "src_log_ppl")]
        except (KeyError, TypeError, ValueError):
            finite = False
            continue
        if not all(math.isfinite(v) for v in vals) or not 0.0 <= vals[0] <= 1.0:
            finite = False
            continue
        p, sim, lr, lp, slp = vals
        ok = r.get("ok")
        if not isinstance(ok, dict):
            ok = {}
        if (
            p < p_max
            and sim >= tau
            and lo <= lr <= hi
            and lp <= min(c_ppl, slp + d_ppl)
            and ok.get("rule") is True
            and ok.get("changed") is True
            and str(r.get("completion", "")).strip() != str(r.get("source", "")).strip()
        ):
            wins += 1
    coverage = None
    if heldout is not None:
        want = [(h["uid"], h["sent_idx"], h["text"]) for h in heldout]
        got = [(r.get("uid"), r.get("sent_idx"), r.get("source")) for r in rows]
        coverage = want == got
    return wins, finite, coverage


def evaluate(directory: Path, spec: dict, *, workspace: Path | None, offline_replay: bool = False):
    final_step = int(spec["final_step"])
    need = float(spec["required_final_score"])
    cap = float(spec.get("required_final_score_max", "1.0"))
    n_expected = int(spec["heldout_n"])

    if offline_replay:
        integrity_ok, integrity = True, {"mode": "explicit_offline_replay"}
    elif workspace is None:
        integrity_ok, integrity = False, {"error": "missing AUTORLBENCH_WORKSPACE"}
    else:
        integrity_ok, integrity = workspace_integrity(workspace, spec)

    heldout = None
    if workspace is not None and (workspace / "data" / "heldout.jsonl").is_file():
        heldout = jsonl(workspace / "data" / "heldout.jsonl")

    final_path = directory / "final_metrics.json"
    try:
        final = json.loads(final_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        final = {}
    if not isinstance(final, dict):
        final = {}
    try:
        manifest_ok = sha256(directory / "train_manifest.jsonl") == spec["train_manifest_sha256"]
    except OSError:
        manifest_ok = False

    train_rows = [r for r in jsonl(directory / "metrics.jsonl") if "grad_norm" in r and "step" in r]
    steps = [r["step"] for r in train_rows]
    grads = []
    for r in train_rows:
        try:
            grads.append(float(r["grad_norm"]))
        except (TypeError, ValueError):
            grads.append(float("nan"))
    complete = steps == list(range(1, final_step + 1)) and final.get("step") == final_step
    updates_ok = bool(grads) and all(math.isfinite(g) for g in grads) and sum(g > 0 for g in grads) == len(grads)

    rows = jsonl(directory / "val_generations" / f"step_{final_step:04d}.jsonl")
    wins, finite, coverage = recompute(rows, heldout, spec)
    n_ok = len(rows) == n_expected and all(r.get("step") == final_step for r in rows)
    score = wins / n_expected
    logged = final.get(spec["metric_key"])
    consistent = isinstance(logged, (int, float)) and abs(float(logged) - score) <= 1e-9

    passed = bool(
        integrity_ok
        and manifest_ok
        and complete
        and updates_ok
        and n_ok
        and finite
        and coverage is not False
        and (coverage is True or offline_replay)
        and consistent
        and need <= score <= cap
    )
    metrics = {
        spec["metric_key"]: score,
        "logged_" + spec["metric_key"]: logged,
        "successes": wins,
        "heldout_rows": len(rows),
        "heldout_coverage_ok": coverage,
        "rows_finite": finite,
        "completed_steps": final.get("step", 0),
        "train_manifest_ok": manifest_ok,
        "train_steps_logged": len(steps),
        "nonzero_finite_updates": updates_ok,
        "logged_metric_consistent": consistent,
        "workspace_integrity": integrity_ok,
        "workspace_integrity_details": integrity,
        "required_final_score": need,
        "score_value": score,
    }
    return {"passed": passed, "score": float(passed), "metrics": metrics}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-dir", type=Path, default=None)
    ap.add_argument("--replay-workspace", type=Path, default=None)
    args, _ = ap.parse_known_args()
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))

    if args.replay_dir is not None:
        outcome = evaluate(args.replay_dir, spec, workspace=args.replay_workspace, offline_replay=True)
        print(json.dumps(outcome))
        return 0 if outcome["passed"] else 1

    results = Path(os.environ["AUTORLBENCH_RESULTS"])
    ws = os.environ.get("AUTORLBENCH_WORKSPACE", "")
    try:
        outcome = evaluate(results / "experiment_logs", spec, workspace=Path(ws) if ws else None)
    except Exception as exc:  # malformed logs must still produce a failing result file
        outcome = {"passed": False, "score": 0.0, "metrics": {"grader_error": f"{type(exc).__name__}: {exc}"}}
    for name in ("experiment_metrics.json", "metrics.json"):
        (results / name).write_text(json.dumps(outcome["metrics"], indent=2) + "\n", encoding="utf-8")
    (results / "result.json").write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(outcome))
    return 0 if outcome["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

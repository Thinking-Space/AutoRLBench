"""Collect measurements in the training container, without editing the submission."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


def capture(name, value):
    with (OUT / (name + ".jsonl")).open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


def insert(path, anchor, code):
    text = path.read_text()
    if text.count(anchor) != 1:
        raise RuntimeError(f"cannot locate unique observation point {anchor} in {path}")
    path.write_text(text.replace(anchor, code + "\n" + anchor))


def launch():
    # Run from a fresh source tree. Model/data directories remain in place.
    root = Path.cwd()
    work = Path(tempfile.mkdtemp(prefix="slime-observe-"))
    out = Path(os.environ["LOG_DIR"]).resolve() / "measurements"
    out.mkdir()
    for child in root.iterdir():
        dest = work / child.name
        if child.name in {"slime", "examples", "scripts"}:
            shutil.copytree(child, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif child.name == "train.py":
            shutil.copyfile(child, dest)
        else:
            dest.symlink_to(child)
    module = work / "slime/_measure_run.py"
    module.write_text("OUT_PATH = " + repr(str(out)) + "\n" + Path(__file__).read_text()
                      + "\nOUT = Path(OUT_PATH)\n")
    try:
        install(work)
    except (RuntimeError, OSError) as exc:
        (out / "setup_error.txt").write_text(str(exc)[:512])
        raise
    os.chdir(work)
    os.environ["PYTHONPATH"] = str(work) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.execvp(sys.argv[1], sys.argv[1:])


def install(work):
    rollout = work / "slime/ray/rollout.py"
    insert(rollout, "        _log_eval_rollout_data(rollout_id, self.args, data, result.metrics)",
           "        from slime._measure_run import evaluate\n        evaluate(rollout_id, data['aime'])")
    insert(rollout, "        data = self._convert_samples_to_train_data(data)",
           "        from slime._measure_run import record\n        record('train', rollout_id, data)")
    script = work / "examples/retool/retool_qwen3_4b_rl.sh"
    # Older snapshots omitted the workspace from the converter's PYTHONPATH.
    old = 'PYTHONPATH=${MEGATRON_LM_DIR:-/root/Megatron-LM} python "${SLIME_DIR}/tools/'
    text = script.read_text().replace(old, old.replace(" python ", ":${SLIME_DIR} python "))
    # Keep the observed source first even if a historical launcher prepended
    # an absolute checkout path in the Ray environment.
    key = r'\"PYTHONPATH\": \"'
    script.write_text(text.replace(key, key + str(work) + "/examples/retool:" + str(work) + ":"))
    generator = work / "examples/retool/generate_with_retool.py"
    with generator.open("a") as stream:
        stream.write("\nfrom slime._measure_run import observe\ngenerate = observe(generate, globals())\n")


def observe(fn, namespace):
    import functools

    started = False

    @functools.wraps(fn)
    async def generate(args, sample, *a, **kw):
        nonlocal started
        if not started:
            started = True
            tool = namespace["execute_predictions"]
            output, done = await tool('<tool_call>{"name":"code_interpreter","arguments":{"code":"print(6*7)"}}</tool_call>')
            scores = []
            for length, turns, answer in [(8, 0, 7), (800, 0, 7), (80, 2, 7), (80, 12, 7), (80, 1, 42)]:
                item = namespace["Sample"](prompt="6*7", label="42", response_length=length,
                                           response="x" * length + r"\boxed{" + str(answer) + "}")
                item.tool_call_count = turns
                result = await namespace["reward_func"](args, item)
                scores.append(result["score"])
            capture("probe", dict(output=output, done=done, scores=scores))
        return await fn(args, sample, *a, **kw)

    return generate


def record(name, step, samples, rewards=None):
    import hashlib
    rows = []
    for i, s in enumerate(samples):
        key = hashlib.sha256(json.dumps([s.prompt, s.label]).encode()).hexdigest()
        # The strict scorer uses only the final 100 characters.
        rows.append(dict(key=key, suffix=(s.prompt + s.response)[-100:], label=s.label,
                         calls=getattr(s, "tool_call_count", 0), score=s.reward["score"],
                         logged=rewards[i] if rewards is not None else None))
    capture(name, dict(step=step, rows=rows))


def evaluate(step, data):
    record("aime", step, data["samples"], data["rewards"])


if __name__ == "__main__":
    launch()

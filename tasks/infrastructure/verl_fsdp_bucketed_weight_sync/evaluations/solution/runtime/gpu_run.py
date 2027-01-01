"""Run a single-GPU experiment only on an idle 80 GB H800."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

OOM = re.compile(rb"(?:torch\.(?:cuda\.)?OutOfMemoryError|CUDA out of memory|CUDA_ERROR_OUT_OF_MEMORY)", re.I)


def device():
    fields = "uuid,name,memory.total,memory.used"
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
        text=True, timeout=20,
    ).strip().splitlines()
    if len(lines) != 1:
        raise ValueError("expected exactly one visible GPU")
    uuid, name, total, used = (x.strip() for x in lines[0].split(","))
    if "H800" not in name or not 79000 <= int(total) <= 83000:
        raise ValueError(f"unexpected device: {name} {total} MiB")
    pids = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True, timeout=20,
    ).strip()
    if pids or int(used) > 1024:
        raise ValueError(f"GPU is busy ({used} MiB allocated)")
    return dict(uuid=uuid, name=name, total_mib=int(total), initial_mib=int(used))


def main():
    receipt = Path(os.environ["LOG_DIR"]) / "gpu_run.json"
    try:
        record = device()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        receipt.write_text(json.dumps(dict(retry=f"GPU preflight: {exc}")))
        print("GPU preflight:", exc, file=sys.stderr)
        return 75
    receipt.write_text(json.dumps(record))
    oom = False
    with subprocess.Popen(sys.argv[1:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        for line in proc.stdout:
            oom |= bool(OOM.search(line))
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
        code = proc.wait()
    record["exit"] = code
    if code and oom:
        record["retry"] = "CUDA out of memory during failed training"
    receipt.write_text(json.dumps(record))
    return code


if __name__ == "__main__":
    sys.exit(main())

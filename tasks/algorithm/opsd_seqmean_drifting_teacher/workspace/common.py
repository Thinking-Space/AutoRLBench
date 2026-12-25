"""Local I/O and reproducibility helpers for the OPSD experiment."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def event(name, **value):
    print(name, json.dumps({'time': datetime.now(timezone.utc).isoformat(), **value},
                           ensure_ascii=False, allow_nan=False), flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_identity(path):
    path = Path(path)
    return {name: sha256(path / name) for name in ('adapter_config.json', 'adapter_model.safetensors')}


def gpu_memory():
    text = subprocess.check_output([
        'nvidia-smi', '--query-gpu=memory.used,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits',
    ], text=True).strip().splitlines()[0]
    used, free, utilization = map(int, text.split(','))
    return {'used_mib': used, 'free_mib': free, 'utilization_percent': utilization}

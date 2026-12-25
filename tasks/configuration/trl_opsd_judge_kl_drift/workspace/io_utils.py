"""Small, dependency-free run identity and data helpers."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if os.environ.get('AUTORLBENCH_PREPARED'):
    sys.path.insert(0, str(Path(os.environ['AUTORLBENCH_PREPARED']) / 'pysite'))
elif (ROOT / '.pysite/prepared.json').is_file():
    sys.path.insert(0, str(ROOT / '.pysite'))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def seed_for(seed, row_id):
    return int.from_bytes(hashlib.sha256(f'{seed}:{row_id}'.encode()).digest()[:4], 'big') % (2**31)


def directory_hash(path):
    files = {p.name: sha256(p) for p in sorted(Path(path).iterdir()) if p.is_file()}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def load_assets(config):
    manifest = json.loads((ROOT / 'assets/manifest.json').read_text())
    for name, digest in manifest['files'].items():
        if sha256(ROOT / 'assets' / name) != digest:
            raise ValueError(f'Asset hash mismatch: {name}')
    rows = read_jsonl(ROOT / 'assets/pairs.jsonl')
    labels = read_jsonl(ROOT / 'assets/teacher_labels.jsonl')
    by_id = {row['id']: row for row in rows}
    gold = {row['id']: row['winner'] for row in labels}
    if len(by_id) != len(rows) or len(gold) != len(labels) or set(by_id) != set(gold):
        raise ValueError('Duplicate or unaligned pair/label IDs')
    if any(set(row) != {'id', 'context', 'response_a', 'response_b'} for row in rows):
        raise ValueError('Student rows must not carry supervision')
    if any(set(row) != {'id', 'winner'} or row['winner'] not in ('A', 'B') for row in labels):
        raise ValueError('Invalid teacher labels')
    schedule = json.loads((ROOT / 'assets/schedule.json').read_text())
    if config['seed'] != schedule['seed'] or config['effective_batch'] != schedule['effective_batch']:
        raise ValueError('Config disagrees with frozen historical schedule')
    ids = schedule['train_ids'][:config['max_steps'] * config['effective_batch']]
    if len(ids) != config['max_steps'] * config['effective_batch']:
        raise ValueError('Insufficient frozen training rows')
    probe_ids = schedule['probe_ids']
    if len(set(ids + probe_ids)) != len(ids + probe_ids):
        raise ValueError('Duplicate training IDs or training/probe overlap')
    def attach(row_id):
        return {**by_id[row_id], 'winner': gold[row_id], 'request_seed': seed_for(config['seed'], row_id)}
    return [attach(i) for i in ids], [attach(i) for i in probe_ids]

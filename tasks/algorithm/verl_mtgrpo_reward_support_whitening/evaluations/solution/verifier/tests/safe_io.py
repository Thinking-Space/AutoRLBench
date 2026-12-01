"""Bounded, no-follow input readers for the MT-GRPO solution verifier."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import stat
MAX_FILE = 16 * 1024**2
CHANNELS = ("turn_1", "turn_2", "report", "session", "zero_weight")

class InvalidEvidence(ValueError):
    pass

def require(condition, reason):
    if not condition:
        raise InvalidEvidence(reason)

def integer(value):
    return isinstance(value, int) and (not isinstance(value, bool))

def finite_number(value):
    if not isinstance(value, (float, int)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def relative_name(value):
    require(isinstance(value, str) and value, 'missing relative file name')
    path = PurePosixPath(value)
    require(not path.is_absolute() and str(path) == value, 'noncanonical file name')
    require(all((part not in ('', '.', '..') for part in path.parts)), 'unsafe file name')
    require('\\' not in value and '\x00' not in value, 'unsafe file name')
    return path

def raw_file(root, name):
    """Open only regular files using no-follow directory and file descriptors."""
    parts = relative_name(name).parts
    directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    file_fd = None
    try:
        for part in parts[:-1]:
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory_fd)
            os.close(directory_fd)
            directory_fd = next_fd
        file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
        before = os.fstat(file_fd)
        require(stat.S_ISREG(before.st_mode), 'archive member is not a regular file')
        require(0 <= before.st_size <= MAX_FILE, 'archive member exceeds size limit')
        chunks, total = ([], 0)
        while True:
            chunk = os.read(file_fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            require(total <= MAX_FILE, 'archive member grew beyond size limit')
        after = os.fstat(file_fd)
        identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        require(identity(before) == identity(after) and total == before.st_size, 'archive member changed during read')
        return b''.join(chunks)
    finally:
        if file_fd is not None:
            os.close(file_fd)
        os.close(directory_fd)

def object_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'duplicate JSON key')
        result[key] = value
    return result

def no_constant(_value):
    raise InvalidEvidence('nonfinite JSON constant')

def check_numbers(value):
    if isinstance(value, float):
        require(math.isfinite(value), 'nonfinite JSON number')
    elif isinstance(value, dict):
        for item in value.values():
            check_numbers(item)
    elif isinstance(value, list):
        for item in value:
            check_numbers(item)

def json_bytes(raw):
    try:
        value = json.loads(raw, object_pairs_hook=object_pairs, parse_constant=no_constant)
        check_numbers(value)
        return value
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InvalidEvidence('invalid JSON bytes') from exc

def json_lines(raw):
    lines = raw.splitlines()
    require(lines and all((line.strip() for line in lines)), 'empty JSONL file or row')
    rows = [json_bytes(line) for line in lines]
    require(all((isinstance(row, dict) for row in rows)), 'JSONL rows must be objects')
    return rows

def inventory(root):
    result = set()
    directory_count = 0

    def visit(directory, depth=0):
        nonlocal directory_count
        directory_count += 1
        require(depth <= 32 and directory_count <= 8192, 'input directory traversal limit exceeded')
        with os.scandir(directory) as entries:
            for entry in entries:
                require(not entry.is_symlink(), 'symlink archive member')
                if entry.is_dir(follow_symlinks=False):
                    visit(Path(entry.path), depth+1)
                else:
                    require(entry.is_file(follow_symlinks=False), 'special archive member')
                    require(len(result) < 4096, 'input file inventory limit exceeded')
                    result.add(Path(entry.path).relative_to(root).as_posix())
    visit(root)
    return result

def at(value, dotted):
    current = value
    for key in dotted.split('.'):
        require(isinstance(current, dict) and key in current, 'required configuration field missing: ' + dotted)
        current = current[key]
    return current

def equal_field(value, dotted, expected):
    actual = at(value, dotted)
    require(type(actual) is type(expected) and actual == expected, 'configuration mismatch: ' + dotted)

def metrics_contract(raw, steps=(1, 2)):
    rows = json_lines(raw)
    require(len(rows) == len(steps), 'smoke must have exactly two per-step metric records')
    results = {}
    for row in rows:
        step = row.get('step')
        require(integer(step) and step in steps and (step not in results), 'missing, extra or duplicate metrics step')
        data = row.get('data')
        require(isinstance(data, dict), 'metrics payload is not an object')
        require(finite_number(data.get('training/global_step')) and data['training/global_step'] == step, 'logged step and actual global step disagree')
        for key in ('actor/pg_loss', 'actor/grad_norm', 'actor/lr', 'critic/score/mean', 'critic/score/min', 'critic/score/max', 'response_length/mean', 'response_length/min', 'response_length/max', 'response_length/clip_ratio'):
            require(finite_number(data.get(key)), 'required finite metric missing: ' + key)
        require(data['actor/grad_norm'] > 0 and data['actor/lr'] > 0, 'smoke lacks nonzero gradient norm or positive learning rate')
        require(math.isclose(data['actor/lr'], 1e-06, rel_tol=1e-06, abs_tol=1e-12), 'recorded learning rate differs from fixed smoke')
        require(0 < data['response_length/min'] <= data['response_length/mean'] <= data['response_length/max'] <= 1024, 'response attention-token length statistics invalid')
        require(0 <= data['response_length/clip_ratio'] <= 1, 'response clip ratio invalid')
        results[step] = data
    require(set(results) == set(steps), 'two completed training steps missing')
    return results

def rollout_contract(raw, step):
    rows = json_lines(raw)
    require(len(rows) == 16, 'each smoke step must archive exactly 16 rollouts')
    for row in rows:
        require(integer(row.get('step')) and row['step'] == step, 'rollout step mismatch')
        require(isinstance(row.get('input'), str) and row['input'], 'rollout input text missing')
        require(isinstance(row.get('output'), str), 'rollout output text missing')
        require(isinstance(row.get('gts'), str), 'rollout ground truth missing')
        for key in ('score', 'acc', 'num_assistant_turns', 'truncated'):
            require(finite_number(row.get(key)), 'rollout scalar missing: ' + key)
        require(row['acc'] in (0, 1) and row['truncated'] in (0, 1), 'rollout boolean scalar is invalid')
        turns = row['num_assistant_turns']
        require(turns in (1, 2, 3), 'assistant turn count is invalid')
        scalar_score = 0.0
        for name in CHANNELS:
            for suffix in ('value', 'valid', 'weight'):
                key = name + '_' + suffix
                require(finite_number(row.get(key)), 'channel scalar missing: ' + key)
                require(row[key] in (0, 1) if suffix in ('valid', 'weight') else 0 <= row[key] <= 1, 'channel scalar out of bounds')
            if row[name + '_valid']:
                scalar_score += row[name + '_value'] * row[name + '_weight']
        require(math.isclose(row['score'], scalar_score, rel_tol=1e-06, abs_tol=1e-06), 'rollout scalar reward/channel sum disagrees')
        require(row['turn_1_valid'] == 1 and row['turn_1_weight'] == 1, 'first-turn scalar channel schedule disagrees')
        require(row['turn_2_valid'] == int(turns >= 2), 'second-turn scalar validity disagrees with turn count')
        require(row['report_valid'] == 0 and row['report_weight'] == 1, 'report scalar channel schedule disagrees')
        require(row['session_weight'] == 1 and row['session_value'] == row['acc'], 'session scalar channel disagrees')
        require(row['zero_weight_weight'] == 0 and row['zero_weight_valid'] == int(turns >= 3), 'zero-weight scalar channel schedule disagrees')
        require(row['zero_weight_value'] == row['report_value'], 'report/zero-weight scalar values disagree')
    return rows

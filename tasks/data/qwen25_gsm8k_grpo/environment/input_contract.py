"""CPU input schema used by the rerun and the independent verifier."""
import hashlib
import json
from pathlib import Path



def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def regular(path, root):
    path, root = Path(path), Path(root)
    relative = path.relative_to(root)
    current = root
    if current.is_symlink():
        raise ValueError('Symlink root is not accepted')
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError('Symlinks are not accepted: ' + str(relative))
    if not path.is_file():
        raise ValueError('Missing regular file: ' + str(relative))
    return path


def read_rows(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)

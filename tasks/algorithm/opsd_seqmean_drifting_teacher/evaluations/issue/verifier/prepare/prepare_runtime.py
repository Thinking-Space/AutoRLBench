"""Trusted pinned preparation; this stage alone may fetch remote inputs."""
import argparse
import gzip
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import random
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile


def sha256(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):value.update(chunk)
    return value.hexdigest()

def valid(path,spec):
    return path.is_file() and path.stat().st_size==spec['bytes'] and sha256(path)==spec['sha256']

def write_unchanged(path,content):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file() and path.read_bytes()==content:return
    temporary=path.with_name(path.name+'.pending')
    temporary.write_bytes(content);temporary.replace(path)

def write_json(path,value):
    write_unchanged(path,(json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode())

def acquire(path,spec,url,seed=None):
    if path.exists():
        if not valid(path,spec):raise ValueError(f'Cached file hash/size mismatch: {path.name}')
        print('[prepare] cache verified',path.name,flush=True);return path
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.partial')
    temporary.unlink(missing_ok=True)
    if seed is not None and seed.is_file():
        if not valid(seed,spec):raise ValueError(f'Seed file hash/size mismatch: {seed.name}')
        try:os.link(seed.resolve(),temporary)
        except OSError:shutil.copyfile(seed,temporary)
        print('[prepare] verified local seed',path.name,flush=True)
    else:
        print('[prepare] fetching pinned file',path.name,flush=True)
        with urllib.request.urlopen(url,timeout=60) as response,temporary.open('wb') as dest:
            shutil.copyfileobj(response,dest,8*1024*1024)
    if not valid(temporary,spec):
        temporary.unlink(missing_ok=True)
        raise ValueError(f'Download hash/size mismatch: {path.name}')
    temporary.replace(path)
    return path

def materialize(source,dest,spec):
    if dest.exists():
        if not valid(dest,spec):raise ValueError(f'Staged file hash/size mismatch: {dest.name}')
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    temporary=dest.with_name(dest.name+'.partial')
    temporary.unlink(missing_ok=True)
    try:os.link(source.resolve(),temporary)
    except OSError:shutil.copyfile(source,temporary)
    temporary.replace(dest)

def check_core(manifest):
    if list(sys.version_info[:2])!=manifest['python']:
        raise RuntimeError('Use the declared Python '+'.'.join(map(str,manifest['python'])))
    found={}
    for name,expected in manifest['core_versions'].items():
        try:actual=metadata.version(name)
        except metadata.PackageNotFoundError:actual=None
        if actual!=expected:
            raise RuntimeError(f'Core stack mismatch: {name}, expected {expected}, found {actual}; '
                               'prepare does not overwrite the base environment')
        found[name]=actual
    return found

def prepare_wheels(args,manifest):
    dest=args.prepared/'pysite';receipt=dest/'installed.json'
    expected=[{k:w[k] for k in ('name','version','sha256','bytes')} for w in manifest['wheels']]
    if dest.exists():
        if not receipt.is_file():raise ValueError('Existing dependency directory has no receipt')
        stored=json.loads(receipt.read_text())
        if stored['wheels']!=expected:raise ValueError('Prepared dependency versions changed')
        present={str(p.relative_to(dest)) for p in dest.rglob('*') if p.is_file()}
        if present!=set(stored['files'])|{'installed.json'}:
            raise ValueError('Prepared dependency file inventory changed')
        for name,spec in stored['files'].items():
            if not valid(dest/name,spec):raise ValueError('Prepared dependency file changed: '+name)
        print('[prepare] task-local dependencies verified',flush=True);return
    args.prepared.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='dependencies-',dir=args.prepared) as folder:
        stage=Path(folder)/'pysite';stage.mkdir()
        for wheel in manifest['wheels']:
            filename=wheel['url'].rsplit('/',1)[1]
            seed=args.wheel_seed/filename if args.wheel_seed else None
            cached=acquire(args.datasets/'wheels'/wheel['sha256']/filename,wheel,wheel['url'],seed)
            with zipfile.ZipFile(cached) as archive:
                for name in archive.namelist():
                    path=PurePosixPath(name)
                    if path.is_absolute() or '..' in path.parts:raise ValueError('Invalid pinned wheel path')
                archive.extractall(stage)
        files={str(p.relative_to(stage)):{'sha256':sha256(p),'bytes':p.stat().st_size}
               for p in sorted(stage.rglob('*')) if p.is_file()}
        write_json(stage/'installed.json',{'wheels':expected,'files':files})
        stage.replace(dest)
    print('[prepare] task-local wheels staged; base packages unchanged',flush=True)


def prepare_model(args, manifest):
    spec = manifest['model']
    # Build the entire pinned14file snapshot first. The unchanged shared fetch
    # helper then materializes this verified cache, never a floating revision.
    alias = spec['repo'] + '@' + spec['revision']
    cache = args.models / alias.replace('/', '__')
    for name, identity in spec['files'].items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Invalid model filename')
        seed = args.model_seed / name if args.model_seed else None
        acquire(cache / name, identity,
                f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{name}", seed)
    environment = dict(os.environ, AUTORLBENCH_MODELS=str(args.models),
                       AUTORLBENCH_DATASETS=str(args.datasets))
    # Qwen/Qwen3.5-4B @851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
    subprocess.run([sys.executable, '-B', str(args.fetch_helper), '--repo', spec['repo'],
                    '--cache-as', alias, '--dest', str(args.workspace / 'models/Qwen3.5-4B')],
                   env=environment, check=True)
    for name, identity in spec['files'].items():
        if not valid(args.workspace / 'models/Qwen3.5-4B' / name, identity):
            raise ValueError('Materialized model mismatch: ' + name)


def prepare_data(args, manifest):
    selected = json.loads(args.selection.read_text())
    expected = manifest['derived']
    dest = args.workspace / 'assets'
    dest.mkdir(parents=True, exist_ok=True)
    if all(valid(dest / name, identity) for name, identity in expected.items()):
        print('[prepare] input tokens verified', flush=True)
        return
    spec = manifest['dataset']
    # nvidia/HelpSteer3 @f6d145777bcbde96137596340fab89793acd1031
    source = acquire(args.datasets / spec['repo'].replace('/', '__') / spec['revision'] /
                     'validation.jsonl.gz', spec, spec['url'], args.dataset_seed)
    rows = [json.loads(line) for line in gzip.decompress(source.read_bytes()).decode().split('\n') if line.strip()]
    if len(rows) != 2017:
        raise ValueError('Unexpected public source size')
    pairs = [(i, row) for i, row in enumerate(rows, 1) if row['overall_preference'] != 0]
    if len(pairs) != 1920:
        raise ValueError('Unexpected non-tied source size')
    rng = random.Random(20261112)
    swaps = [False] * 960 + [True] * 960
    rng.shuffle(swaps)
    lookup = {}
    for (index, row), swap in zip(pairs, swaps, strict=True):
        a, b = (2, 1) if swap else (1, 2)
        winner = 1 if row['overall_preference'] < 0 else 2
        lookup[f'hs3-val-{index:04d}'] = ({'context': row['context'],
            'response_a': row[f'response{a}'], 'response_b': row[f'response{b}']},
            'A' if winner == a else 'B')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.workspace / 'models/Qwen3.5-4B', local_files_only=True)
    module_spec = importlib.util.spec_from_file_location('rubric', args.workspace / 'common_prompt.py')
    rubric = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(rubric)
    privilege = ('\n\n【仅训练可见的标注信息】人类对这两个回答的整体偏好是：回答 {winner} 更好。'
                 '请结合这一信息继续完成上述逐维评审；整体偏好不意味着它在每个维度都更好。'
                 '保持原有输出格式，不提及标注信息，不编造支持结论的事实。')

    def encode(text):
        rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tokenizer.encode(rendered, add_special_tokens=False)

    def pack(row_id):
        row, winner = lookup[row_id]
        text = rubric.pairwise_prompt_common_template.format(
            query=json.dumps(row['context'], ensure_ascii=False),
            response_a=row['response_a'], response_b=row['response_b'])
        seed = int.from_bytes(hashlib.sha256(f'42:{row_id}'.encode()).digest()[:4], 'big') % (2 ** 31)
        if seed != selected['request_seeds'][row_id]:
            raise ValueError('Request seed drift')
        result = {'id': row_id, 'student': encode(text),
                  'teacher': encode(text + privilege.format(winner=winner)), 'winner': winner, 'seed': seed}
        if max(len(result['student']), len(result['teacher'])) + 4096 > 16384:
            raise ValueError('Context budget exceeded')
        return result

    training = [pack(row_id) for row_id in selected['train_ids']]
    heldout = [pack(row_id) for row_id in selected['probe_ids']]
    if len(training) != 160 or len(heldout) != 32:
        raise ValueError('Unexpected fixed recipe size')
    if {tuple(row['student']) for row in training} & {tuple(row['student']) for row in heldout}:
        raise ValueError('Training/heldout content overlap')
    for name, data in [('train_prompt_ids.jsonl', training), ('heldout_prompt_ids.jsonl', heldout)]:
        content = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in data).encode()
        if len(content) != expected[name]['bytes'] or hashlib.sha256(content).hexdigest() != expected[name]['sha256']:
            raise ValueError('Derived token input differs from recorded data: ' + name)
        write_unchanged(dest / name, content)
    write_json(dest / '.complete.json', {'dataset_revision': spec['revision'], 'files': expected})
    print('[prepare] train160/probe32 token inputs rebuilt byte-identically', flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ['manifest', 'selection', 'workspace', 'models', 'datasets', 'prepared', 'fetch-helper']:
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ['model-seed', 'dataset-seed', 'wheel-seed']:
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    core = check_core(manifest)
    args.prepared.mkdir(parents=True, exist_ok=True)
    prepare_model(args, manifest)
    prepare_data(args, manifest)
    prepare_wheels(args, manifest)
    environment = {'PYTHONPATH': '/autorlbench/prepared/pysite', 'PYTHONDONTWRITEBYTECODE': '1',
                   'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'}
    child = dict(os.environ, PYTHONPATH=str(args.prepared / 'pysite'), PYTHONDONTWRITEBYTECODE='1')
    for wheel in manifest['wheels']:
        actual = subprocess.check_output([sys.executable, '-B', '-c',
            'import importlib.metadata as m,sys; print(m.version(sys.argv[1]))', wheel['name']],
            env=child, text=True).strip()
        if actual != wheel['version']:
            raise ValueError('Prepared dependency version mismatch: ' + wheel['name'])
    write_unchanged(args.prepared / 'env', ''.join(k + '=' + v + '\n' for k, v in environment.items()).encode())
    write_json(args.prepared / 'ready.json', {'status': 'PREPARED', 'core_versions': core,
        'model_revision': manifest['model']['revision'], 'dataset_revision': manifest['dataset']['revision'],
        'training_rows': 160, 'heldout_rows': 32, 'base_environment_modified': False})
    print('[prepare] READY; no GPU workload started', flush=True)


if __name__ == '__main__':
    main()


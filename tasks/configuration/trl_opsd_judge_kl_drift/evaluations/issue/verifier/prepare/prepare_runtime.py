"""Pinned, cache-first runtime preparation. Never installs into the base interpreter."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata as metadata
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


def prepare_model(args,manifest):
    spec=manifest['model'];cache=args.models/spec['repo'].replace('/','__')/spec['revision']
    dest=args.prepared/'model'
    for name,identity in spec['files'].items():
        path=PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts:raise ValueError('Invalid model filename')
        staged=dest/name
        if valid(staged,identity):continue
        seed=args.model_seed/name if args.model_seed else None
        source=acquire(cache/name,identity,
            f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{name}",seed)
        materialize(source,staged,identity)
    write_json(dest/'opsd_model_manifest.json',{'repo':spec['repo'],'revision':spec['revision'],
        'files':{n:f['sha256'] for n,f in spec['files'].items()}})
    print('[prepare] model verified',len(spec['files']),'files',flush=True)


def prepare_data(args,manifest):
    assets=args.workspace/'assets';assets.mkdir(parents=True,exist_ok=True)
    selection=args.selection.read_bytes()
    schedule=json.loads(selection)
    staged=assets/'schedule.json'
    if staged.exists() and staged.read_bytes()!=selection:
        raise ValueError('Runtime schedule differs from the pinned selection')
    write_unchanged(staged,selection)
    missing=[]
    for name,spec in manifest['derived'].items():
        path=assets/name
        if path.exists() and not valid(path,spec):raise ValueError('Derived data changed: '+name)
        if not path.exists():missing.append(name)
    if missing:
        spec=manifest['dataset']
        cache=args.datasets/spec['repo'].replace('/','__')/spec['revision']/'validation.jsonl.gz'
        source=acquire(cache,spec,spec['url'],args.dataset_seed)
        rows=[json.loads(line) for line in gzip.decompress(source.read_bytes()).decode().split('\n') if line.strip()]
        if len(rows)!=2017:raise ValueError('Unexpected source record count')
        pairs=[(i,r) for i,r in enumerate(rows,1) if r['overall_preference']!=0]
        if len(pairs)!=1920:raise ValueError('Unexpected preference-pair count')
        rng=random.Random(20261112);swaps=[False]*960+[True]*960;rng.shuffle(swaps)
        bundles=[]
        for (index,row),swap in zip(pairs,swaps,strict=True):
            a,b=(2,1) if swap else (1,2);winner=1 if row['overall_preference']<0 else 2
            key=f'hs3-val-{index:04d}'
            bundles.append(({'id':key,'context':row['context'],'response_a':row[f'response{a}'],
                'response_b':row[f'response{b}']},{'id':key,'winner':'A' if winner==a else 'B'}))
        rng.shuffle(bundles);selected=set(schedule['train_ids']+schedule['probe_ids'])
        for i,name in enumerate(('pairs.jsonl','teacher_labels.jsonl')):
            content=''.join(json.dumps(x[i],ensure_ascii=False)+'\n' for x in bundles if x[0]['id'] in selected).encode()
            expected=manifest['derived'][name]
            if len(content)!=expected['bytes'] or hashlib.sha256(content).hexdigest()!=expected['sha256']:
                raise ValueError('Rebuilt data differs from the recorded inputs: '+name)
            write_unchanged(assets/name,content)
    original=json.loads((assets/'manifest.json').read_text())['files']
    for name,digest in original.items():
        if sha256(assets/name)!=digest:raise ValueError('Runtime asset changed: '+name)
    print('[prepare] data verified; original pair/label bytes preserved',flush=True)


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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','selection','workspace','models','datasets','prepared'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--model-seed',type=Path,help='Optional existing model files; every file still hash/size checked')
    parser.add_argument('--dataset-seed',type=Path,help='Optional cached compressed source; still verified')
    parser.add_argument('--wheel-seed',type=Path,help='Optional cached pinned wheels; still verified')
    args=parser.parse_args();manifest=json.loads(args.manifest.read_text())
    core=check_core(manifest)
    args.prepared.mkdir(parents=True,exist_ok=True)
    prepare_model(args,manifest);prepare_data(args,manifest);prepare_wheels(args,manifest)
    environment={'PYTHONPATH':'/autorlbench/prepared/pysite','PYTHONDONTWRITEBYTECODE':'1',
                 'HF_HUB_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
                 'TOKENIZERS_PARALLELISM':'false'}
    child_env=dict(os.environ,**environment)
    child_env['PYTHONPATH']=str((args.prepared/'pysite').resolve())
    child_env['AUTORLBENCH_PREPARED']=str(args.prepared.resolve())
    for name,version in [('json5','0.17.3'),('json_repair','0.64.10'),('fla-core','0.4.1')]:
        actual=subprocess.check_output([sys.executable,'-B','-c',
            'import importlib.metadata as m,sys; print(m.version(sys.argv[1]))',name],env=child_env,text=True).strip()
        if actual!=version:raise ValueError('Task-local dependency version mismatch: '+name)
    checked=subprocess.check_output([sys.executable,'-B',str(args.workspace/'train.py'),'--check-inputs'],
                                   env=child_env,text=True)
    counts=json.loads(checked)
    write_unchanged(args.prepared/'env',''.join(k+'='+v+'\n' for k,v in environment.items()).encode())
    try:standalone_flash=metadata.version('flash-attn')
    except metadata.PackageNotFoundError:standalone_flash=None
    ready={'status':'PREPARED','core_versions':core,'model_revision':manifest['model']['revision'],
        'dataset_revision':manifest['dataset']['revision'],'train_rows':counts['train_rows'],
        'probe_rows':counts['probe_rows'],'standalone_flash_attn_distribution':standalone_flash,
        'attention_note':'Training uses SDPA/FLA. Standalone flash-attn and the vLLM bundled backend are distinct; '
                         'actual vLLM backend is recorded when sampling runs.',
        'base_environment_modified':False,'gpu_training_started':False}
    write_json(args.prepared/'ready.json',ready)
    print('[prepare] READY',json.dumps(ready),flush=True)


if __name__=='__main__':
    main()

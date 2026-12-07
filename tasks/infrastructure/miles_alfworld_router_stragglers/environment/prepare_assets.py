"""Fetch pinned public assets and regenerate exact game manifests. Network: prepare only."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

p=argparse.ArgumentParser()
p.add_argument("--workspace",type=Path,required=True)
p.add_argument("--assets",type=Path,required=True)
p.add_argument("--local-model",type=Path)
p.add_argument("--local-archives",type=Path)
a=p.parse_args()
env=Path(__file__).resolve().parent
assets=a.assets.resolve()
assets.mkdir(parents=True,exist_ok=True)
already_prepared=(assets/".complete").is_file()
(assets/".complete").unlink(missing_ok=True)
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()
def verify(path,row):
    if not path.is_file() or path.stat().st_size!=row["size"] or sha(path)!=row["sha256"]:
        raise RuntimeError(f"Asset integrity mismatch: {path}")
def transfer(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(dest.suffix+".partial")
    shutil.copy2(source,tmp)
    tmp.replace(dest)
def download(url,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(dest.suffix+".partial")
    with urllib.request.urlopen(url,timeout=180) as response,tmp.open("wb") as out:
        shutil.copyfileobj(response,out,1024*1024)
    tmp.replace(dest)
model=json.loads((env/"model_assets.json").read_text())
model_dir=assets/"Qwen3-4B"
model_dir.mkdir(exist_ok=True)
for row in model["files"]:
    dest=model_dir/row["name"]
    if not dest.exists():
        if a.local_model:
            transfer(a.local_model/row["name"],dest)
        else:
            os.environ.setdefault("HF_HUB_DISABLE_XET","1")
            sys.modules.setdefault("hf_xet",None)
            from huggingface_hub import hf_hub_download
            source=Path(hf_hub_download(repo_id=model["repo"],revision=model["revision"],filename=row["name"]))
            transfer(source,dest)
    verify(dest,row)
    print("Model verified:",row["name"],flush=True)
# The HF files above reproduce the actual historical local model, not extra
# files such as a different added-tokens/special-token config from another distribution.
data=json.loads((env/"data_assets.json").read_text())
archives=assets/"archives"
archives.mkdir(exist_ok=True)
for row in data["archives"]:
    dest=archives/row["name"]
    if not dest.exists():
        if a.local_archives:
            transfer(a.local_archives/row["name"],dest)
        else:
            download(row["url"],dest)
    verify(dest,row)
    print("Archive verified:",row["name"],flush=True)
games=assets/"alfworld"
games.mkdir(exist_ok=True)
for row in ([] if already_prepared and (games/"json_2.1.1").is_dir() else data["archives"]):
    with zipfile.ZipFile(archives/row["name"]) as z:
        for name in z.namelist():
            path=PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts:
                raise RuntimeError("Unsafe archive path")
        z.extractall(games)
manifests=assets/"manifests"
subprocess.run([sys.executable,"-m","alfworld_adapter.data","--data-root",str(games),"--output",str(manifests)],cwd=a.workspace,check=True)
for row in data["manifests"]:
    path=manifests/row["name"]
    verify(path,row)
    assert sum(1 for _ in path.open())==row["rows"]
    print("Manifest verified:",row["name"],flush=True)
(assets/".complete").write_text("model and data verified\n")

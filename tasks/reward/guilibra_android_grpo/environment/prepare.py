"""Install the pinned Python overlay and materialize model and task data in their runtime mounts."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request

env = Path(os.environ["AUTORLBENCH_ENVIRONMENT"])
ws = Path(os.environ["AUTORLBENCH_WORKSPACE"])
prepared = Path(os.environ["AUTORLBENCH_PREPARED"])
prepared.mkdir(parents=True,exist_ok=True)
assets=json.loads((env/"inputs.json").read_text())
packages=json.loads((env/"runtime-assets.json").read_text())
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def fetch_hf(kind, spec, wanted, dst):
    cmd=[sys.executable,str(env/"fetch_hf.py"),"--type",kind,"--repo",spec["repo"],"--revision",spec["revision"],"--cache-as",spec["repo"]+"--"+spec["revision"],"--dest",str(dst)]
    for name in wanted:
        cmd.extend(["--allow",name])
    subprocess.run(cmd,check=True)
def download_runtime(folder):
    paths=[]
    for pkg in packages:
        path=folder/Path(urllib.parse.urlparse(pkg["url"]).path).name
        with urllib.request.urlopen(pkg["url"],timeout=120) as response,path.open("wb") as target:
            shutil.copyfileobj(response,target)
        if path.stat().st_size!=pkg["size"] or sha(path)!=pkg["sha256"]:
            raise ValueError("Distribution identity mismatch for "+pkg["name"])
        paths.append(str(path))
    target=prepared/"pysite"
    target.mkdir(exist_ok=True)
    subprocess.run([sys.executable,"-m","pip","install","--quiet","--no-cache-dir","--no-deps","--no-index","--no-build-isolation","--upgrade","--target",str(target),*paths],check=True)
    return target
with tempfile.TemporaryDirectory(prefix="autorlbench-fetch-") as temp:
    tmp=Path(temp)
    site=download_runtime(tmp)
    model=assets["model"]
    incoming = tmp/"model"
    fetch_hf("model",model,model["files"],incoming)
    (ws/"model").mkdir(parents=True,exist_ok=True)
    for name,digest in model["files"].items():
        path=incoming/name
        if sha(path)!=digest or path.stat().st_size!=model["sizes"][name]:
            raise ValueError("Model file identity mismatch for "+name)
        target=ws/"model"/name
        if target.exists():
            if sha(target)==digest: continue
            raise ValueError("Previously prepared model has changed")
        try:
            os.link(path,target)
        except OSError:
            shutil.copy2(path,target)
    dataset=assets["dataset"]
    fetch_hf("dataset",dataset,[dataset["file"]],tmp/"dataset")
    shard=tmp/"dataset"/dataset["file"]
    if shard.stat().st_size!=dataset["size"] or sha(shard)!=dataset["sha256"]:
        raise ValueError("Data shard identity mismatch")
    process_env=dict(os.environ,PYTHONPATH=str(site)+os.pathsep+os.environ.get("PYTHONPATH",""))
    subprocess.run([sys.executable,str(env/"prepare_data.py"),str(shard),str(env/"private/rows.json"),str(ws/"data")],env=process_env,check=True)
    subprocess.run([sys.executable,"-c","import torch, torchvision, vllm, tensordict, torchdata, omegaconf, datasets, transformers, qwen_vl_utils, accelerate; assert torch.__version__.split('+')[0]=='2.8.0' and vllm.__version__.split('+')[0]=='0.11.0' and transformers.__version__=='4.57.3'"],env=process_env,check=True)

"""Fetch public HF assets only; never use a training checkpoint."""
import hashlib,json,os,shutil,sys,urllib.request
from pathlib import Path
env=Path(__file__).resolve().parent
p=Path(os.environ["AUTORLBENCH_PREPARED"]);p.mkdir(parents=True,exist_ok=True)
(p/".cpu-prepare-complete").unlink(missing_ok=True)
model=json.loads((env/"model_assets.json").read_text())
cache=os.environ.get("LOCAL_PUBLIC_MODEL_CACHE")
def verify_or_fetch(dst,row,url,local=None):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        tmp=dst.with_suffix(dst.suffix+".partial")
        if local:
            with Path(local).open("rb") as src,tmp.open("wb") as f:shutil.copyfileobj(src,f,1024*1024)
        else:
            with urllib.request.urlopen(url,timeout=180) as src,tmp.open("wb") as f:shutil.copyfileobj(src,f,1024*1024)
        tmp.replace(dst)
    with dst.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
    assert dst.stat().st_size==row["size"] and digest==row["sha256"],dst
    print("Verified",dst.name,flush=True)
for row in model["files"]:
    name=row["name"]
    verify_or_fetch(p/"assets/Qwen3-4B-Base"/name,row,f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{name}",Path(cache)/name if cache else None)
for row in json.loads((env/"math_assets.json").read_text()):
    verify_or_fetch(p/"assets/math"/row["name"],row,row["url"])


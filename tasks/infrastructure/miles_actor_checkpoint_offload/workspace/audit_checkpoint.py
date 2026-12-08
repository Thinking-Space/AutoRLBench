import json,sys,math
from pathlib import Path
import torch
import torch.distributed.checkpoint as dcp
KEYS=("decoder.final_layernorm.weight","embedding.word_embeddings.weight")
def stats(path):
    reader=dcp.FileSystemReader(str(path))
    meta=reader.read_metadata().state_dict_metadata
    ans={}
    for target in KEYS:
        matches=[k for k in meta if k==target or k=="model."+target]
        if len(matches)!=1: raise RuntimeError(f"Missing or ambiguous model key {target}: {matches}")
        key=matches[0];m=meta[key]
        obj={key:torch.empty(m.size,dtype=m.properties.dtype,device="cpu")}
        dcp.load(obj,storage_reader=reader,no_dist=True)
        t=obj[key].reshape(-1);count=0;ss=0.
        for x in t.split(1048576):
            z=x.float()
            if not torch.isfinite(z).all(): raise RuntimeError("Nonfinite model tensor "+key)
            count+=int(torch.count_nonzero(z));ss+=float(torch.dot(z,z))
        ans[target]=dict(key=key,shape=list(m.size),numel=t.numel(),nonzero=count,zero_fraction=1-count/t.numel(),l2=math.sqrt(ss))
        del t,obj
    return ans
def audit(base,out):
    target=out/"checkpoint_stats"
    target.mkdir(parents=True,exist_ok=True)
    (target/"base.json").write_text(json.dumps(stats(base),indent=2)+"\n")
    for role,d in [("actor",out/"checkpoints"),("critic",out/"checkpoints_critic")]:
        dest=target/role
        dest.mkdir(exist_ok=True)
        for p in sorted(d.glob("iter_*")):
            if (p/".metadata").exists():
                (dest/(p.name+".json")).write_text(json.dumps(stats(p),indent=2)+"\n")
if __name__=="__main__":
    if sys.argv[1]=="--base-only":
        print(json.dumps(stats(Path(sys.argv[2])),indent=2))
    else:
        audit(Path(sys.argv[1]),Path(sys.argv[2]))

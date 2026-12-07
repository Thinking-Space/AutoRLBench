import json,sys,math,re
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
    b=stats(base);assert all(x["nonzero"]>0 for x in b.values())
    records={}
    for role,d in [("actor",out/"checkpoints"),("critic",out/"checkpoints_critic")]:
        records[role]={p.name:stats(p) for p in sorted(d.glob("iter_*")) if (p/".metadata").exists()}
        if not records[role]: raise RuntimeError("No model checkpoint for "+role)
    probes=[json.loads(p.read_text()) for p in sorted((out/"probes").glob("*.json"))]
    log=(out/"train.log").read_text(errors="replace")
    grads={key:[float(x) for x in re.findall(re.escape(key)+r"""['"]?\s*:\s*([-+0-9.eE]+)""",log)] for key in ("train/grad_norm","train/critic-grad_norm")}
    entries=[x for x in probes if x["stage"]=="save_entry"];inputs=[x for x in probes if x["stage"]=="save_input"]
    steps={x["step"] for x in inputs}
    coverage=bool(steps and all({x["rank"] for x in rows if x["step"]==s}==set(range(4)) for s in steps for rows in (entries,inputs)))
    critic_ok=all(t["nonzero"]>0 for ck in records["critic"].values() for t in ck.values())
    result=dict(base=b,checkpoints=records,probes=probes,grad_norms=grads,probe_coverage=coverage,critic_tensor_stats_present=critic_ok)
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print("CHECKPOINT_AUDIT",json.dumps({"probe_coverage":coverage,"critic_tensor_stats_present":critic_ok,"actor_checkpoint_count":len(records["actor"]),"probe_count":len(probes)}),flush=True)
    print("CHECKPOINT_NORMS",json.dumps(records),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="--base-only": print(json.dumps(stats(Path(sys.argv[2])),indent=2))
    else: audit(Path(sys.argv[1]),Path(sys.argv[2]))

import json, os
from pathlib import Path
import torch

@torch.no_grad()
def observe(worker, rollout_id, stage):
    if worker.role != "actor": return
    from miles.backends.megatron_utils.update_weight.common import named_params_and_buffers
    backup=worker.weights_backuper.get("actor")
    rank=torch.distributed.get_rank()
    n=ref_nz=live_nz=bad=nt=0
    max_abs=0.
    for name,p in named_params_and_buffers(worker.args,worker.model,convert_to_global_name=worker.args.megatron_to_hf_mode=="raw"):
        ref=backup[name]
        assert p.shape==ref.shape, name
        if not p.numel(): continue
        stride=max(1,p.numel()//64)
        x=p.detach().reshape(-1)[::stride][:64].float().cpu()
        y=ref.detach().reshape(-1)[::stride][:64].float().cpu()
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise RuntimeError("Nonfinite checkpoint probe: "+name)
        d=(x-y).abs()
        n+=x.numel(); ref_nz+=int(torch.count_nonzero(y)); live_nz+=int(torch.count_nonzero(x))
        bad+=int(torch.count_nonzero(d)); max_abs=max(max_abs,float(d.max()));nt+=1
    rec=dict(stage=stage,step=rollout_id,rank=rank,tensors=nt,samples=n,reference_nonzero=ref_nz,live_nonzero=live_nz,mismatch_samples=bad,max_abs=max_abs)
    path=Path(os.environ["RESULT_DIR"])/"probes"; path.mkdir(exist_ok=True,parents=True)
    (path/f"{rollout_id:04d}-{rank:02d}-{stage}.json").write_text(json.dumps(rec)+"\n")
    print("CHECKPOINT_PROBE "+json.dumps(rec),flush=True)

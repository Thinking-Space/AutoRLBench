import json, glob, os, sys
from collections import defaultdict

DIR_A="/workspace/src/slime_cua/downloaded_rollouts/osworld-full-v27seq-02-v27all34000-allgpu15-ne16-ms50-hn10-img1-t07-tp08-20260716222450"
DIR_B="/workspace/src/slime_cua/downloaded_rollouts/osworld-full-v27seq-01-hf16532-allgpu15-ne16-ms50-hn10-img1-t07-tp08-20260716194357"
DIR_C="/workspace/rollout_results/qwen3vlthink4b_osworld_trajs_q3vl_azcopy/osworld_trajs_q3vl"
OUT="/workspace/src/slime_cua/traj_viewer/manifest.json"

def polar_index(d, model):
    s=json.load(open(glob.glob(f"{d}/metadata/*_summary.json")[0]))
    base=f"{d}/osworld_qwen3vl_aml_full"
    dirmap={n.replace("task_","",1):os.path.join(base,n) for n in os.listdir(base)}
    tasks=[]
    for t in s["tasks"]:
        r=t["results"][0]
        td=dirmap.get(t["task_id"])
        ses=glob.glob(f"{td}/ses_*.json") if td else []
        tasks.append({"model":model,"task_id":t["example_id"],"domain":t["domain"],
            "instruction":t["instruction"],"score":r.get("osworld_score"),
            "status":r.get("status"),"n_steps":r.get("trace_count") or 0,
            "runs":[None],"ses_path":ses[0] if ses else None})
    return tasks

def c_index(dirC):
    runs=sorted(os.listdir(dirC))  # q3vlthink4g32, r2..r5
    # scores per (run, task_id)
    scores=defaultdict(dict)  # run -> task_id -> (score,status)
    traj=defaultdict(dict)     # run -> task_id -> path
    domain_of={}
    for run in runs:
        rroot=os.path.join(dirC,run,run)
        if not os.path.isdir(rroot): continue
        for shard in os.listdir(rroot):
            sdir=os.path.join(rroot,shard)
            rj=os.path.join(sdir,"summary","results.json")
            if os.path.isfile(rj):
                try:
                    for rec in json.load(open(rj)):
                        scores[run][rec["task_id"]]=(rec.get("score"),rec.get("status"))
                except Exception: pass
            # traj files
            for tj in glob.glob(f"{sdir}/pyautogui/screenshot/qwen3-vl/*/*/traj.jsonl"):
                parts=tj.split("/")
                task_id=parts[-2]; domain=parts[-3]
                traj[run][task_id]=tj; domain_of[task_id]=domain
    # merge into per-task with runs list
    all_tasks=defaultdict(lambda:{"runs":{}})
    for run in runs:
        for tid,path in traj[run].items():
            sc,st=scores[run].get(tid,(None,None))
            all_tasks[tid]["runs"][run]={"score":sc,"status":st,"traj_path":path}
        # also tasks scored but maybe no traj
    out=[]
    runlabel={r:("r%d"%(i+1)) for i,r in enumerate(runs)}
    for tid,info in all_tasks.items():
        runs_present=list(info["runs"].keys())
        # mean score across runs present
        scs=[info["runs"][r]["score"] for r in runs_present if info["runs"][r]["score"] is not None]
        out.append({"model":"C","task_id":tid,"domain":domain_of.get(tid,"?"),
            "instruction":None,"score":(sum(scs)/len(scs) if scs else None),
            "status":None,"n_steps":None,
            "runs":[{"run":r,"label":runlabel[r],"score":info["runs"][r]["score"],
                     "status":info["runs"][r]["status"],"traj_path":info["runs"][r]["traj_path"]}
                    for r in runs_present]})
    return out, runlabel

print("indexing A...", file=sys.stderr); A=polar_index(DIR_A,"A")
print("indexing B...", file=sys.stderr); B=polar_index(DIR_B,"B")
print("indexing C...", file=sys.stderr); C,runlabel=c_index(DIR_C)

# fill C instructions from A's map (same task_ids)
instr_map={t["task_id"]:t["instruction"] for t in A}
dom_map={t["task_id"]:t["domain"] for t in A}
for t in C:
    t["instruction"]=instr_map.get(t["task_id"])
    if t["domain"]=="?" or not t["domain"]: t["domain"]=dom_map.get(t["task_id"],"?")

manifest={"models":{
    "A":{"name":"v27all34000","desc":"OV2/MAGE step 34000 (single attempt)","dir":DIR_A,"has_images":True},
    "B":{"name":"hf16532","desc":"checkpoint step 16532 (single attempt)","dir":DIR_B,"has_images":True},
    "C":{"name":"qwen3vl-think-4b","desc":"5-run eval (no screenshots in export)","dir":DIR_C,"has_images":False,"run_labels":runlabel},
 },"tasks":A+B+C}
json.dump(manifest, open(OUT,"w"))
from collections import Counter
print(f"A tasks={len(A)}  B tasks={len(B)}  C tasks={len(C)}  total={len(A)+len(B)+len(C)}", file=sys.stderr)
print("C runs label map:", runlabel, file=sys.stderr)
print("A img present:", sum(1 for t in A if t['ses_path']), "/", len(A), file=sys.stderr)
print("manifest ->", OUT, "size", os.path.getsize(OUT), file=sys.stderr)

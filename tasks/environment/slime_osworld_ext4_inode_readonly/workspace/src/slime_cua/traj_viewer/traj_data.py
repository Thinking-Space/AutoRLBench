"""Unified data-access layer for the OSWorld trajectory viewer.
Formats: DISK_TRAJ_MODELS (W30/W31/V28/NOGD/HYB012/HYB0123) = on-disk traj.jsonl +
on-disk JPG screenshots. HYB012/HYB0123 are the mage_hybrid agent (computer_use +
bash): a step's observation is a screenshot OR the previous bash call's
stdout/stderr as text. HYB012 comes from a Polar-trace reconstruction, so that
text is pre-extracted by build_hyb012_inputs.py into a per-task
bash_outputs.json; HYB0123 ships the runtime's own artifacts, which already
carry it inline in action_results (see RUNTIME_HYBRID_MODELS).
Legacy: A/B = Polar ses_*.json (base64 JPEG per step),
C = nested traj.jsonl (no images). Legacy paths kept for older manifests."""
import json, glob, os, re, base64, functools, collections

HERE=os.path.dirname(os.path.abspath(__file__))
MANIFEST=json.load(open(os.path.join(HERE,"manifest.json")))
CACHE=os.path.join(HERE,"img_cache"); os.makedirs(CACHE,exist_ok=True)

# lookups
_TASKS={}   # (model,task_id) -> task rec
for t in MANIFEST["tasks"]:
    _TASKS[(t["model"],t["task_id"])]=t

def models(): return MANIFEST["models"]
def manifest_tasks(): return MANIFEST["tasks"]

def _clean_response(resp_msgs):
    parts=[]
    for m in resp_msgs:
        c=m.get("content")
        if isinstance(c,str): parts.append(c)
        elif isinstance(c,list):
            for p in c:
                if p.get("type")=="text": parts.append(p.get("text",""))
    return "\n".join(parts).strip()

def _split_thought_action(txt):
    """Return (thought, action_text). Thought = before 'Action:'; action = 'Action:' line + tool_calls."""
    if not txt: return "",""
    # remove trailing </think> markers
    action=""
    idx=txt.find("Action:")
    if idx>=0:
        thought=txt[:idx].replace("</think>","").strip()
        action=txt[idx:].strip()
    else:
        thought=txt.replace("</think>","").strip()
    return thought, action

@functools.lru_cache(maxsize=8)
def _load_ses(ses_path):
    return json.load(open(ses_path))

# on-disk format: <domain>/<example_id>/{traj.jsonl, trajectory_metadata.json, screenshots/}
# W30/W31 = v27_wvfit iters; V28 = v28 iter_0032000 baseline; NOGD = same ckpt via nogdrive proxy
# HYB012 = hyb012 i10000 through the mage_hybrid agent (computer_use + bash)
# HYB0123 = hyb0123-term i32320, same agent but shipped as the *runtime's* task
#   artifacts: <host>/<batch_task>/<session>/{artifact_manifest.json, traj.jsonl,
#   step_N.jpg}. There, screenshot_file is the screen *after* the step, and the
#   bash stdout a step saw sits inline in the previous row's action_results.
RUNTIME_HYBRID_MODELS={"HYB0123"}
HYBRID_MODELS={"HYB012"}|RUNTIME_HYBRID_MODELS   # two-tool agents: observation is image *or* text
DISK_TRAJ_MODELS={"W30","W31","V28","NOGD"}|HYBRID_MODELS
V27_ITER=DISK_TRAJ_MODELS  # back-compat alias

@functools.lru_cache(maxsize=64)
def _load_v27(tj_path):
    out=[]
    for line in open(tj_path):
        line=line.strip()
        if not line: continue
        try: out.append(json.loads(line))
        except: pass
    return out

_RT_DECODER=json.JSONDecoder(strict=False)

@functools.lru_cache(maxsize=16)
def _load_runtime(tj_path):
    """Parse a runtime-written traj.jsonl.

    Not line-based like _load_v27: bash stdout is echoed verbatim into
    action_results, so a record can carry raw C1 control bytes (mojibake from a
    mis-decoded page) and even span physical lines. Line splitting drops those
    steps silently, which is worse than being slow -- scan with raw_decode."""
    txt=open(tj_path,encoding="utf-8",errors="replace").read()
    out=[];i=0;n=len(txt)
    while i<n:
        while i<n and txt[i] in " \r\n\t": i+=1
        if i>=n: break
        try: obj,i=_RT_DECODER.raw_decode(txt,i)
        except json.JSONDecodeError: break
        out.append(obj)
    return out

def _rt_tools(j):
    """Tool per executed action, in order. bash actions are dicts; GUI ones are
    pyautogui source strings."""
    return ["bash" if isinstance(a,dict) and a.get("action_type")=="bash"
            else "computer_use" for a in (j.get("actions") or [])]

def _rt_bash_text(j):
    """The text the *next* step saw, or None if the next step saw a screenshot.

    Mirrors MAGEHybridAgent._make_current_step_input: the model is fed bash
    output iff this step's last tool was bash. Uses info['output'] (already
    truncated to the 5000-char budget the model actually saw), not
    info['raw_output'] (untruncated -- up to 35 MB in this batch)."""
    tools=_rt_tools(j)
    if not tools or tools[-1]!="bash": return None
    parts=[]
    for r in (j.get("action_results") or []):
        info=r.get("info") or {}
        if info.get("tool_name")=="bash":
            parts.append(info.get("output") or info.get("raw_output") or "")
    return "\n".join(parts)

@functools.lru_cache(maxsize=64)
def _load_inputs(tdir):
    """bash_outputs.json side-car: per-step model input (image | bash-output text).
    Index-aligned with traj.jsonl. Returns [] when absent."""
    p=os.path.join(tdir,"bash_outputs.json")
    if not os.path.isfile(p): return []
    try: return json.load(open(p)).get("steps") or []
    except Exception: return []

def _tool_names(j):
    out=[]
    for tc in (j.get("tool_calls") or []):
        if isinstance(tc,dict):
            n=tc.get("name") or (tc.get("function") or {}).get("name")
            if n: out.append(n)
    return out

def get_traj(model, task_id, run=None):
    rec=_TASKS.get((model,task_id))
    if not rec: return None
    if model in RUNTIME_HYBRID_MODELS:
        return _get_traj_runtime(model,task_id,rec)
    if model in DISK_TRAJ_MODELS:
        tdir=rec.get("task_dir")
        tj=os.path.join(tdir,"traj.jsonl") if tdir else None
        hybrid=model in HYBRID_MODELS
        inputs=_load_inputs(tdir) if (hybrid and tdir) else []
        steps=[]
        if tj and os.path.isfile(tj):
            for i,j in enumerate(_load_v27(tj)):
                if hybrid:
                    # traj.jsonl carries `response` (str) + parsed `tool_calls`
                    th,ac=_split_thought_action(j.get("response") or "")
                else:
                    th,ac=_split_thought_action(_clean_response(j.get("response_messages",[])))
                sf=j.get("screenshot_file")
                st={"idx":i,"thought":th,"action":ac,"reward":j.get("reward"),
                    "has_image":bool(sf),
                    "image_url":(f"/img/{model}/{task_id}/{i}" if sf else None)}
                if hybrid:
                    inp=inputs[i] if i<len(inputs) else None
                    # the reconstruction re-uses the last *history* image when a step's
                    # real input was bash text, so screenshot_file alone is not the
                    # input kind - the side-car (from the raw prompt) is authoritative.
                    kind=(inp or {}).get("kind") or ("image" if sf else "text")
                    st["input_kind"]=kind
                    if kind=="text":
                        st["has_image"]=False; st["image_url"]=None
                        st["input_text"]=(inp or {}).get("text","")
                        st["input_truncated"]=bool((inp or {}).get("truncated"))
                        st["input_full_chars"]=(inp or {}).get("full_chars")
                        # 873/7939 bash calls in this batch printed nothing at all;
                        # that is real data, not a missing side-car entry.
                        if inp is None: st["input_missing"]=True
                    st["tools"]=_tool_names(j)
                    st["tool_calls"]=j.get("tool_calls") or []
                    st["finish_reason"]=j.get("finish_reason")
                    st["format_parse_status"]=j.get("format_parse_status")
                steps.append(st)
        out={"model":model,"task_id":task_id,"domain":rec["domain"],
             "instruction":rec["instruction"],"score":rec["score"],"status":rec["status"],
             "has_images":True,"both_failed":rec.get("both_failed"),"diag":rec.get("diag"),
             "error":rec.get("error"),"score_delta":rec.get("score_delta"),
             "flipped":rec.get("flipped"),"peer_score":rec.get("peer_score"),
             "steps":steps}
        if hybrid:
            out["hybrid"]=True
            out["end_reason"]=rec.get("end_reason")
            out["n_text_steps"]=sum(1 for s in steps if s.get("input_kind")=="text")
            out["n_image_steps"]=sum(1 for s in steps if s.get("input_kind")=="image")
        return out
    if model in ("A","B"):
        ses=rec.get("ses_path")
        if not ses or not os.path.isfile(ses): return {"error":"session file missing","steps":[]}
        d=_load_ses(ses)
        traces=d.get("trajectory",{}).get("traces",[])
        steps=[]
        for i,t in enumerate(traces):
            th,ac=_split_thought_action(_clean_response(t.get("response_messages",[])))
            steps.append({"idx":i,"thought":th,"action":ac,
                          "reward":t.get("reward"),"has_image":True,
                          "image_url":f"/img/{model}/{task_id}/{i}"})
        return {"model":model,"task_id":task_id,"domain":rec["domain"],
                "instruction":rec["instruction"],"score":rec["score"],"status":rec["status"],
                "has_images":True,"steps":steps}
    else:  # C
        runs=rec.get("runs",[])
        chosen=None
        if run: chosen=next((r for r in runs if r["run"]==run or r["label"]==run),None)
        if not chosen and runs: chosen=runs[0]
        if not chosen: return {"error":"no runs","steps":[]}
        tj=chosen["traj_path"]
        steps=[]
        if os.path.isfile(tj):
            for li,line in enumerate(open(tj)):
                line=line.strip()
                if not line: continue
                try: j=json.loads(line)
                except: continue
                th,ac=_split_thought_action(j.get("response",""))
                if not ac and j.get("actions"): ac="Action: "+"; ".join(j["actions"])
                steps.append({"idx":j.get("step_num",li+1)-1,"thought":th,"action":ac,
                              "actions":j.get("actions",[]),"reward":j.get("reward"),
                              "has_image":False})
        return {"model":model,"task_id":task_id,"domain":rec["domain"],
                "instruction":rec["instruction"],"score":chosen.get("score"),
                "status":chosen.get("status"),"has_images":False,
                "run":chosen["label"],"runs":[r["label"] for r in runs],"steps":steps}

def _get_traj_runtime(model, task_id, rec):
    """Runtime-artifact hybrid batch (HYB0123).

    Step i (0-based) saw: the bash output of step i-1 if that step ended on a
    bash call, otherwise the screenshot written *before* it ran -- which is
    step_{i}.jpg, since the runtime names step_N.jpg for the screen after step
    N and step_0.jpg for the initial observation."""
    tdir=rec.get("task_dir")
    rows=_load_runtime(os.path.join(tdir,"traj.jsonl")) if tdir else []
    steps=[]
    for i,j in enumerate(rows):
        th,ac=_split_thought_action(j.get("response") or "")
        prev_text=_rt_bash_text(rows[i-1]) if i>0 else None
        kind="text" if prev_text is not None else "image"
        st={"idx":i,"thought":th,"action":ac,"reward":None,
            "input_kind":kind,
            "has_image":kind=="image",
            "image_url":(f"/img/{model}/{task_id}/{i}" if kind=="image" else None),
            "tools":_rt_tools(j),
            "tool_calls":[],          # response still carries the raw <tool_call> blocks
            "done":j.get("done")}
        if kind=="text":
            st["input_text"]=prev_text
            # the runtime already capped what the model saw at 5000 chars and
            # appended its own marker, so anything longer is that marker's doing
            st["input_truncated"]="[Output truncated:" in prev_text
            st["input_full_chars"]=len(prev_text)
        steps.append(st)
    return {"model":model,"task_id":task_id,"domain":rec["domain"],
            "instruction":rec["instruction"],"score":rec["score"],
            "status":rec["status"],"error":rec.get("error"),
            "has_images":True,"hybrid":True,
            "end_reason":rec.get("end_reason"),"host":rec.get("host"),
            "session_id":rec.get("session_id"),
            "manifest_steps":rec.get("steps"),
            "n_text_steps":sum(1 for s in steps if s["input_kind"]=="text"),
            "n_image_steps":sum(1 for s in steps if s["input_kind"]=="image"),
            "steps":steps}

def get_image(model, task_id, step):
    """Return (bytes, mimetype) for a step screenshot. None if unavailable."""
    if model in RUNTIME_HYBRID_MODELS:
        rec=_TASKS.get((model,task_id))
        tdir=rec.get("task_dir") if rec else None
        if not tdir: return None
        rows=_load_runtime(os.path.join(tdir,"traj.jsonl"))
        if step<0 or step>=len(rows): return None
        # a text step never had a screen of its own; step_{step}.jpg would be the
        # stale frame the previous bash call left behind
        if step>0 and _rt_bash_text(rows[step-1]) is not None: return None
        p=os.path.join(tdir,f"step_{step}.jpg")
        if not os.path.isfile(p): return None
        return open(p,"rb").read(),"image/jpeg"
    if model in DISK_TRAJ_MODELS:
        rec=_TASKS.get((model,task_id))
        tdir=rec.get("task_dir") if rec else None
        if not tdir: return None
        tj=os.path.join(tdir,"traj.jsonl")
        if not os.path.isfile(tj): return None
        js=_load_v27(tj)
        if step<0 or step>=len(js): return None
        if model in HYBRID_MODELS:
            # suppress the stale history image the reconstruction wrote for
            # text-observation steps (the model never saw a new screen there)
            inputs=_load_inputs(tdir)
            if step<len(inputs) and inputs[step].get("kind")=="text": return None
        sf=js[step].get("screenshot_file")
        if not sf: return None
        p=os.path.join(tdir,sf)
        if not os.path.isfile(p): return None
        return open(p,"rb").read(),"image/jpeg"
    if model not in ("A","B"): return None
    cdir=os.path.join(CACHE,model,task_id); cf=os.path.join(cdir,f"step_{step}.jpg")
    if os.path.isfile(cf):
        return open(cf,"rb").read(),"image/jpeg"
    rec=_TASKS.get((model,task_id))
    if not rec or not rec.get("ses_path"): return None
    d=_load_ses(rec["ses_path"])
    traces=d.get("trajectory",{}).get("traces",[])
    if step<0 or step>=len(traces): return None
    # the screenshot the model saw at this step = image in this step's prompt (last image)
    url=None
    for m in traces[step].get("prompt_messages",[]):
        c=m.get("content")
        if isinstance(c,list):
            for p in c:
                if p.get("type")=="image_url":
                    u=p["image_url"]; url=u.get("url") if isinstance(u,dict) else u
    if not url: return None
    b64=url.split(",",1)[1] if "," in url else url
    raw=base64.b64decode(b64)
    os.makedirs(cdir,exist_ok=True)
    with open(cf,"wb") as f: f.write(raw)
    return raw,"image/jpeg"

if __name__=="__main__":
    import sys
    # self-test
    for model,tid in [("W30","bb5e4c0d-f964-439c-97b6-bdb9747de3f4"),
                      ("V28","bb5e4c0d-f964-439c-97b6-bdb9747de3f4"),
                      ("NOGD","bb5e4c0d-f964-439c-97b6-bdb9747de3f4"),
                      ("HYB012","bb5e4c0d-f964-439c-97b6-bdb9747de3f4")]:
        tr=get_traj(model,tid)
        if not tr: print(model,"NO TASK"); continue
        print(f"[{model}] {tr.get('domain')} score={tr.get('score')} steps={len(tr['steps'])} "
              f"has_images={tr['has_images']} delta={tr.get('score_delta')} flipped={tr.get('flipped')}")
        s0=tr["steps"][0]
        print(f"    step0 thought[:80]={s0['thought'][:80]!r}")
        print(f"    step0 action[:80]={s0['action'][:80]!r}")
        im=get_image(model,tid,0)
        print(f"    step0 image: {'OK '+str(len(im[0]))+'B '+im[1] if im else 'NONE'}")

    # ---- HYB012 (mage_hybrid): every step is image-input or text-input
    print("\n--- HYB012 hybrid input-kind self-test ---")
    M="HYB012"
    hyb=[t for t in MANIFEST["tasks"] if t["model"]==M]
    print(f"manifest rows: {len(hyb)}  domains: {len(set(t['domain'] for t in hyb))}")
    ok=True
    tid="bb5e4c0d-f964-439c-97b6-bdb9747de3f4"
    tr=get_traj(M,tid)
    kinds=[s.get("input_kind") for s in tr["steps"]]
    print(f"task {tid}: {len(tr['steps'])} steps  kinds={kinds}")
    print(f"  hybrid={tr.get('hybrid')} end_reason={tr.get('end_reason')} "
          f"n_text={tr.get('n_text_steps')} n_image={tr.get('n_image_steps')}")
    img_i=next((i for i,k in enumerate(kinds) if k=="image"),None)
    txt_i=next((i for i,k in enumerate(kinds) if k=="text"),None)
    if img_i is None or txt_i is None:
        ok=False; print("  FAIL: need one image step and one text step in this task")
    else:
        si=tr["steps"][img_i]
        print(f"  IMAGE step {img_i}: has_image={si['has_image']} url={si['image_url']} "
              f"tools={si.get('tools')} input_text={'input_text' in si}")
        im=get_image(M,tid,img_i)
        print(f"    get_image -> {'OK '+str(len(im[0]))+'B '+im[1] if im else 'NONE'}")
        if not im or not si["has_image"] or "input_text" in si: ok=False; print("    FAIL")
        st=tr["steps"][txt_i]
        print(f"  TEXT step {txt_i}: has_image={st['has_image']} url={st['image_url']} "
              f"tools={st.get('tools')} truncated={st.get('input_truncated')} "
              f"full_chars={st.get('input_full_chars')}")
        print(f"    input_text[:160]={st['input_text'][:160]!r}")
        im2=get_image(M,tid,txt_i)
        print(f"    get_image -> {'UNEXPECTED IMAGE' if im2 else 'None (suppressed, correct)'}")
        if st["has_image"] or im2 or st.get("input_missing"): ok=False; print("    FAIL")
        prev=tr["steps"][txt_i-1] if txt_i>0 else None
        if prev is not None:
            print(f"    prev step tools={prev.get('tools')} (expect bash)")

    # a truncated bash output somewhere in the batch
    trunc=None
    for t in hyb:
        d=get_traj(M,t["task_id"])
        for s in d["steps"]:
            if s.get("input_truncated"): trunc=(t["task_id"],s); break
        if trunc: break
    if trunc:
        tid2,s=trunc
        print(f"  truncated sample: {tid2} step {s['idx']} full_chars={s['input_full_chars']} "
              f"kept={len(s['input_text'])} marker={'truncated' in s['input_text']}")
        if "truncated" not in s["input_text"]: ok=False; print("    FAIL: no truncation marker")
    else:
        print("  no truncated step found"); ok=False

    # whole-batch consistency sweep
    tot=collections.Counter(); miss=0; noimg=0; empty=0
    for t in hyb:
        d=get_traj(M,t["task_id"])
        for s in d["steps"]:
            tot[s.get("input_kind")]+=1
            if s.get("input_missing"): miss+=1
            if s.get("input_kind")=="text" and s.get("input_text")=="": empty+=1
            if s.get("input_kind")=="image" and not s.get("image_url"): noimg+=1
    print(f"  batch sweep: {dict(tot)}  missing-sidecar-entry={miss}  image-without-url={noimg}")
    print(f"  (informational) text steps whose bash command printed nothing: {empty}")
    if miss or noimg or tot.get(None): ok=False
    print("SELFTEST:", "OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)

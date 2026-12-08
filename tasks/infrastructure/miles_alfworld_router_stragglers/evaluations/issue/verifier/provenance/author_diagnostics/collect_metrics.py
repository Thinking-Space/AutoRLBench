"""Collect native and environment metrics from authentic stdout."""
import ast,json,re,sys
from pathlib import Path
p=Path(sys.argv[1])
expected=int(sys.argv[2]) if len(sys.argv)>2 else 3
rollout,train,evals,native,router,engine={},{},{},{},[],[]
for line in (p/"train.log").open(errors="replace"):
    for tag,dest in (("ALFWORLD_BATCH ",rollout),("ALFWORLD_EVAL ",evals)):
        if tag in line:
            record=json.loads(line.split(tag,1)[1])
            dest[record["rollout_id"]]=record
    if "Launch router with args:" in line:
        router.extend(int(x) for x in re.findall(r"balance_abs_threshold[\x27\x22]?\s*[:=]\s*(\d+)",line))
    if len(rollout)<expected and "#running-req:" in line and "#queue-req:" in line:
        engine.append({"raw":line.strip(),"running":int(re.search(r"#running-req:\s*(\d+)",line)[1]),"queued":int(re.search(r"#queue-req:\s*(\d+)",line)[1])})
    m=re.search(r"(?<![\w-])(step|perf|eval) (\d+): (\{.*\})",line)
    if not m:continue
    try:d=ast.literal_eval(m[3])
    except (SyntaxError,ValueError):continue
    if m[1]=="step" and "train/grad_norm" in d:train[int(m[2])]=d
    elif m[1]=="perf":native[int(m[2])]=d
for name,records in (("rollout",rollout),("train",train),("eval",evals),("native_perf",native)):
    dest=p/"metrics"/name;dest.mkdir(parents=True,exist_ok=True)
    for i,d in records.items():(dest/f"{i:04d}.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
(p/"engine_load.jsonl").write_text("".join(json.dumps(x)+"\n" for x in engine))
rows=list(rollout.values())
seconds=sum(x["perf/rollout_time"] for x in rows)
episodes=sum(x["rollout/alfworld/episodes"] for x in rows)
summary=dict(actor_steps=sorted(train),rollout_steps=sorted(rollout),eval_steps=sorted(evals),router_thresholds=router,engine_records=len(engine),episodes_per_second=episodes/seconds if seconds else None)
(p/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
assert sorted(rollout)==list(range(expected)) and sorted(train)==list(range(expected)),summary
assert all(x["rollout/alfworld/episodes"]==128 for x in rows)
assert router and engine and list((p/"wandb").rglob("*.wandb")),summary
print(summary)

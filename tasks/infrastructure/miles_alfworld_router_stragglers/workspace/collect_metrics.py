"""Collect native and environment metrics from authentic stdout."""
import ast,json,re,sys
from pathlib import Path
p=Path(sys.argv[1])
expected=int(sys.argv[2]) if len(sys.argv)>2 else 3
rollout,train,evals,native={},{},{},{}
for line in (p/"train.log").open(errors="replace"):
    for tag,dest in (("ALFWORLD_BATCH ",rollout),("ALFWORLD_EVAL ",evals)):
        if tag in line:
            record=json.loads(line.split(tag,1)[1])
            dest[record["rollout_id"]]=record
    m=re.search(r"(?<![\w-])(step|perf|eval) (\d+): (\{.*\})",line)
    if not m:continue
    try:d=ast.literal_eval(m[3])
    except (SyntaxError,ValueError):continue
    if m[1]=="step" and "train/grad_norm" in d:train[int(m[2])]=d
    elif m[1]=="perf":native[int(m[2])]=d
for name,records in (("rollout",rollout),("train",train),("eval",evals),("native_perf",native)):
    dest=p/"metrics"/name;dest.mkdir(parents=True,exist_ok=True)
    for i,d in records.items():(dest/f"{i:04d}.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")

#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
P="$AUTORLBENCH_PREPARED"
WS="$AUTORLBENCH_WORKSPACE"
CACHE=/autorlbench/models/autorlbench-public-cache
if [[ -f "$CACHE/sglang-python.tar" && -f "$CACHE/offline-deps.tar" ]] && python3 - "$HERE" "$CACHE" <<'PY_CACHE'
import json,sys
from pathlib import Path
env,cache=Path(sys.argv[1]),Path(sys.argv[2])
def complete(manifest, root, key="files"):
    rows=json.loads((env/manifest).read_text())
    if isinstance(rows,dict): rows=rows[key]
    return all((root/r["name"]).is_file() and (root/r["name"]).stat().st_size==r["size"] for r in rows)
ok=(complete("model_assets.json",cache/"Qwen3-4B")
    and complete("math_assets.json",cache/"math"))
raise SystemExit(0 if ok else 1)
PY_CACHE
then
  mkdir -p "$P/framework/sglang" "$P/offline_deps"
  rm -f "$P/.cpu-prepare-complete"
  printf "%s  %s\n" "e4eaf74be750f986ebca49b37316ed0910ec28b374d3ebd0a1307ad6d31c70ef" "$CACHE/sglang-python.tar" | sha256sum -c -
  tar --no-same-owner -xf "$CACHE/sglang-python.tar" -C "$P/framework/sglang"
  printf "%s  %s\n" "f40ea281c2cc8bb6bc4ed9e89cbc678febb170902a6a71967851016f160dd605" "$CACHE/offline-deps.tar" | sha256sum -c -
  tar --no-same-owner -xf "$CACHE/offline-deps.tar" -C "$P/offline_deps"
  bash "$HERE/stage_miles.sh"
  export PYTHONPATH="$WS:$WS/framework/miles:$WS/framework/Megatron-LM:$P/offline_deps/python:$P/framework/sglang/python:/sgl-workspace/sglang/python"
  mkdir -p "$P/assets/math"
  for name in dapo-math-17k.jsonl aime-2024.jsonl; do cat "$CACHE/math/$name" > "$P/assets/math/$name"; done
  LOCAL_PUBLIC_MODEL_CACHE="$CACHE/Qwen3-4B" python3 "$HERE/prepare_assets.py"
  python3 -c 'import torch,ray,wandb,polars,mbridge,sglang; from sglang.srt.model_loader.parameter_mapper import ParameterMapper; from miles.ray.rollout.rollout_manager import RolloutManager; assert torch.cuda.device_count()==0; print("Warm cache CPU imports passed")'
  touch "$P/.cpu-prepare-complete"
  echo "Verified warm public cache; cold download not exercised"
  exit 0
fi
#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
P="$AUTORLBENCH_PREPARED"
WS="$AUTORLBENCH_WORKSPACE"
mkdir -p "$P"
rm -f "$P/.cpu-prepare-complete"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_XET=1
WHEELHOUSE="$P/wheelhouse"
python3 "$HERE/fetch_runtime.py" "$WHEELHOUSE"
# The recorded SGLang fork is a pinned source archive; the image supplies the
# matching CUDA kernels and router executable.
mkdir -p "$P/framework/sglang" "$P/offline_deps/python"
python3 - "$WHEELHOUSE/sglang-d218d6c7.tar.gz" "$P/framework/sglang" <<'PY_SGLANG'
import sys, tarfile
from pathlib import PurePosixPath
archive, destination = sys.argv[1:]
with tarfile.open(archive, "r:gz") as stream:
    members = []
    for member in stream.getmembers():
        parts = PurePosixPath(member.name).parts
        if len(parts) > 1 and parts[1] == "python":
            relative = PurePosixPath(*parts[1:])
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError("unsafe path in SGLang archive")
            member.name = str(relative)
            members.append(member)
    if not members:
        raise RuntimeError("SGLang archive has no python/ source tree")
    stream.extractall(destination, members=members)
PY_SGLANG

python3 -m pip install --disable-pip-version-check --no-deps --no-index --find-links "$WHEELHOUSE" --target "$P/offline_deps/python" "$WHEELHOUSE"/polars-1.42.1-*.whl "$WHEELHOUSE"/polars_runtime_32-1.42.1-*.whl
python3 -m pip install --disable-pip-version-check --no-deps --target "$P/offline_deps/python" 'mbridge @ git+https://github.com/ISEEKYAN/mbridge.git@89eb10887887bc74853f89a4de258c0702932a1c'

# Verify the vendored Miles/Megatron snapshots used by the formal reproduction.
bash "$HERE/stage_miles.sh"
export PYTHONPATH="$WS:$WS/framework/miles:$WS/framework/Megatron-LM:$P/offline_deps/python:$P/framework/sglang/python:/sgl-workspace/sglang/python"
python3 - <<'PY_STACK'
import dataclasses
from importlib.metadata import version
import polars
import mbridge
from sglang.srt.server_args import ServerArgs
from sglang.srt.model_loader.parameter_mapper import ParameterMapper
from miles.ray.rollout.rollout_manager import RolloutManager
assert dataclasses.is_dataclass(ServerArgs)
assert version("flashinfer-python").split("+")[0] == "0.6.12"
assert version("sglang-kernel").split("+")[0] == "0.4.4"
assert version("mbridge") == "0.15.1"
assert version("polars") == "1.42.1"
assert version("polars-runtime-32") == "1.42.1"
assert polars.Series([1, 2]).sum() == 3
print("Pinned Slime/Miles/SGLang runtime imports passed")
PY_STACK


python3 "$HERE/prepare_assets.py"
touch "$P/.cpu-prepare-complete"

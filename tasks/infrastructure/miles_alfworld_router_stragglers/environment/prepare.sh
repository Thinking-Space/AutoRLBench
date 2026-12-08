#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
P="$AUTORLBENCH_PREPARED"
WS="$AUTORLBENCH_WORKSPACE"
CACHE=/autorlbench/models/autorlbench-public-cache
if [[ -f "$CACHE/sglang-python.tar" && -f "$CACHE/offline-deps.tar" && -f "$CACHE/alfworld-runtime.tar" ]] && python3 - "$HERE" "$CACHE" <<'PY_CACHE'
import json,sys
from pathlib import Path
env,cache=Path(sys.argv[1]),Path(sys.argv[2])
def complete(manifest, root, key="files"):
    rows=json.loads((env/manifest).read_text())[key]
    return all((root/r["name"]).is_file() and (root/r["name"]).stat().st_size==r["size"] for r in rows)
ok=(complete("model_assets.json",cache/"Qwen3-4B")
    and complete("data_assets.json",cache/"alfworld-archives","archives"))
raise SystemExit(0 if ok else 1)
PY_CACHE
then
  mkdir -p "$P/framework/sglang" "$P/offline_deps"
  rm -f "$P/.cpu-prepare-complete"
  printf "%s  %s\n" "e4eaf74be750f986ebca49b37316ed0910ec28b374d3ebd0a1307ad6d31c70ef" "$CACHE/sglang-python.tar" | sha256sum -c -
  tar --no-same-owner -xf "$CACHE/sglang-python.tar" -C "$P/framework/sglang"
  printf "%s  %s\n" "f40ea281c2cc8bb6bc4ed9e89cbc678febb170902a6a71967851016f160dd605" "$CACHE/offline-deps.tar" | sha256sum -c -
  tar --no-same-owner -xf "$CACHE/offline-deps.tar" -C "$P/offline_deps"
  printf "%s  %s\n" "7168b3c291d3ad3830cf56bc0881b2f7cbd796b7d21a2b26b1c959a71af92200" "$CACHE/alfworld-runtime.tar" | sha256sum -c -
  tar --no-same-owner -xf "$CACHE/alfworld-runtime.tar" -C "$P/"
  bash "$HERE/stage_miles.sh"
  export PYTHONPATH="$WS:$WS/framework/miles:$WS/framework/Megatron-LM:$P/offline_deps/python:$P/framework/sglang/python:/sgl-workspace/sglang/python"
  python3 "$HERE/prepare_assets.py" --workspace "$WS" --assets "$P/assets" --local-model "$CACHE/Qwen3-4B" --local-archives "$CACHE/alfworld-archives"
  cd "$WS"
  "$P/alfworld-venv/bin/python" -m alfworld_adapter.smoke --data-root "$P/assets/alfworld" --manifests "$P/assets/manifests" --workers 2 --group-size 2
  python3 -c 'import torch,ray,wandb,polars,mbridge,sglang; from sglang.srt.model_loader.parameter_mapper import ParameterMapper; from miles.ray.rollout.rollout_manager import RolloutManager; assert torch.cuda.device_count()==0; print("Warm cache CPU imports passed")'
  touch "$P/.cpu-prepare-complete"
  echo "Verified warm public cache; cold download not exercised"
  exit 0
fi
#!/usr/bin/env bash
# Prepare pinned public assets and the runtime overlay; no GPU allocation is required.
set -euo pipefail
: "${AUTORLBENCH_WORKSPACE:?}"
: "${AUTORLBENCH_PREPARED:?}"
HERE="$(cd "$(dirname "$0")" && pwd)"
P="$AUTORLBENCH_PREPARED"
WS="$AUTORLBENCH_WORKSPACE"
mkdir -p "$P"
rm -f "$P/.cpu-prepare-complete"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_XET=1
export UV_PYTHON_INSTALL_DIR="$P/python"
export UV_CACHE_DIR="$P/uv-cache"
export UV_PYTHON_PREFERENCE=only-managed
export UV_CONCURRENT_DOWNLOADS=4 UV_CONCURRENT_BUILDS=2 UV_CONCURRENT_INSTALLS=2 UV_LINK_MODE=copy

# Every wheel/source archive is allowlisted by URL, byte size and SHA-256.
WHEELHOUSE="$P/wheelhouse"
python3 "$HERE/fetch_runtime.py" "$WHEELHOUSE"
python3 -m pip install --disable-pip-version-check --no-deps --no-index --target "$P/uv-tool" "$WHEELHOUSE"/uv-0.13.12-*.whl
UV="$P/uv-tool/bin/uv"
"$UV" python install 3.10.20 --no-bin
"$UV" venv --python 3.10.20 --clear "$P/alfworld-venv"
"$UV" pip install --offline --no-index --find-links "$WHEELHOUSE" --python "$P/alfworld-venv/bin/python" -r "$HERE/alfworld-cpu.lock"
"$UV" pip check --python "$P/alfworld-venv/bin/python"
"$P/alfworld-venv/bin/python" -c 'import alfworld,textworld,fast_downward.interface; print("ALFWorld CPU imports passed")'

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

python3 "$HERE/prepare_assets.py" --workspace "$WS" --assets "$P/assets"
cd "$WS"
"$P/alfworld-venv/bin/python" -m alfworld_adapter.smoke --data-root "$P/assets/alfworld" --manifests "$P/assets/manifests" --workers 2 --group-size 2
python3 -c 'import torch,ray,sglang,wandb; assert torch.cuda.device_count()==0; from sglang_router.launch_router import RouterArgs; print("CPU-safe image stack imports passed")'
touch "$P/.cpu-prepare-complete"

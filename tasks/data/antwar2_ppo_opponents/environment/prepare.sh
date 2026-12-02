#!/usr/bin/env bash
set -euo pipefail
cd "${AUTORLBENCH_WORKSPACE:-$(dirname "$0")/../workspace}"
python3 - <<'PY'
from pathlib import Path
import hashlib, io, os, tarfile, urllib.error, urllib.request
rev = "fd52d2337b6711f0f3a239216f48720c125750be"
url = f"https://raw.githubusercontent.com/THU-CST-SAST/AAArena/{rev}/assets/antwar2.tar.gz"
sha256 = "889fe0958761b8ebc77033ca5d58f044b8b20da648b0dc06dca0ae203f0d9d2f"
# A prepared local copy (runtime asset cache) short-circuits the download; it
# passes through the same pinned sha256 gate, so a stale or wrong cache file
# can never satisfy this check. Otherwise fetch with stall-tolerant resume:
# a read that stalls longer than the socket timeout is retried from the bytes
# already received (Range), and the same checksum rejects corrupted bodies.
data = None
cache_candidates = []
_env_root = os.environ.get("AUTORLBENCH_DATASETS", "")
if _env_root:
    cache_candidates.append(Path(_env_root) / "antwar2.tar.gz")
cache_candidates.append(Path("/autorlbench/datasets/antwar2.tar.gz"))
for candidate in cache_candidates:
    try:
        blob = candidate.read_bytes()
    except OSError:
        continue
    if hashlib.sha256(blob).hexdigest() == sha256:
        data = blob
        break
if data is None:
    data = b""
    for attempt in range(40):
        try:
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={len(data)}-"} if data else {}
            )
            with urllib.request.urlopen(req, timeout=120) as response:
                if data and response.status != 206:
                    data = b""  # server ignored the range; restart the whole body
                    continue
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    data += chunk
            break
        except (TimeoutError, urllib.error.URLError, OSError):
            continue
    else:
        raise RuntimeError("AntWar2 release download did not complete")
if hashlib.sha256(data).hexdigest() != "889fe0958761b8ebc77033ca5d58f044b8b20da648b0dc06dca0ae203f0d9d2f":
    raise ValueError("AntWar2 release checksum mismatch")
src = "games/antwar2/players/pool/anon__9412d83e51907ae0__9b525ca95e372f19__v2/"
with tarfile.open(fileobj=io.BytesIO(data)) as archive:
    for member in archive:
        if not member.isfile() or not member.name.endswith(".py"):
            continue
        if member.name.startswith(src+"SDK/") or member.name in [src+n for n in ("main.py","common.py","protocol.py")]:
            dest = Path("player")/member.name.removeprefix(src)
        elif member.name.startswith("games/antwar2/public_sdk/ai_greedy/"):
            dest = Path("opponent")/Path(member.name).name
        else:
            continue
        if ".." in dest.parts: raise ValueError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(archive.extractfile(member).read())
PY

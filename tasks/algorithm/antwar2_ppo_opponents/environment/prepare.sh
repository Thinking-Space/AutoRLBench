#!/usr/bin/env bash
set -euo pipefail
cd "${AUTORLBENCH_WORKSPACE:-$(dirname "$0")/../workspace}"
python3 - <<'PY'
from pathlib import Path
import hashlib, io, tarfile, urllib.request
rev = "fd52d2337b6711f0f3a239216f48720c125750be"
url = f"https://raw.githubusercontent.com/THU-CST-SAST/AAArena/{rev}/assets/antwar2.tar.gz"
data = urllib.request.urlopen(url, timeout=120).read()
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

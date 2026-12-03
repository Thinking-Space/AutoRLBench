"""Stage verified Python additions on the image's interpreter, retaining its Torch build."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen

here = Path(__file__).resolve().parent
prepared = Path(os.environ["AUTORLBENCH_PREPARED"])
manifest = here / "linux-cp312.json"
identity = hashlib.sha256(manifest.read_bytes() + Path(__file__).read_bytes()).hexdigest()[:16]
site = prepared / ("pysite-" + identity)
if (sys.platform, platform.machine(), sys.version_info[:2]) != ("linux", "x86_64", (3, 12)):
    raise RuntimeError("The runtime requires the declared CPython 3.12 Linux x86_64 image")
prepared.mkdir(parents=True, exist_ok=True)
if not site.is_dir():
    with tempfile.TemporaryDirectory(dir=prepared, prefix=".stage-") as work:
        staging = Path(work)
        payload = staging / "site"
        wheels = []
        gym = dict(filename="gym-0.21.0.tar.gz", size=1544944,
                   sha256="0fd1ce165c754b4017e37a617b097c032b8c3feb8a0394ccc8777c7c50dddff3",
                   url="https://files.pythonhosted.org/packages/4b/48/920cea66177b865663fde5a9390a59de0ef3b642ad98106ac1d8717d7005/gym-0.21.0.tar.gz")
        for artifact in [*json.loads(manifest.read_text()), gym]:
            file = staging / artifact["filename"]
            with urlopen(artifact["url"], timeout=120) as response, file.open("wb") as out:
                shutil.copyfileobj(response, out)
            if file.stat().st_size != artifact["size"] or hashlib.sha256(file.read_bytes()).hexdigest() != artifact["sha256"]:
                raise ValueError(f"Integrity check failed for {file.name}")
            if file.suffix == ".whl":
                wheels.append(str(file))
        subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check", "install",
                        "--no-index", "--no-deps", "--no-compile", "--target", str(payload), *wheels],
                       env={**os.environ, "TMPDIR": str(staging), "PIP_NO_CACHE_DIR": "1"}, check=True)
        # PYTHONPATH targets do not execute setuptools' site-packages .pth hook.
        # Gym imports the removed stdlib distutils module while loading its optional video wrapper.
        shutil.copytree(payload / "setuptools/_distutils", payload / "distutils")
        with tarfile.open(staging / gym["filename"]) as archive:
            archive.extractall(staging, filter="data")
        shutil.copytree(staging / "gym-0.21.0/gym", payload / "gym")
        shutil.copy2(here / "LICENSE.gym", payload / "gym/LICENSE.md")
        registration = payload / "gym/envs/registration.py"
        text = registration.read_text()
        original = "metadata.entry_points().get(entry_point, [])"
        if text.count(original) != 1:
            raise ValueError("Unexpected Gym registry API")
        registration.write_text(text.replace(original, "metadata.entry_points(group=entry_point)"))
        for path in sorted(payload.rglob("*"), reverse=True):
            if path.is_file() or path.is_dir():
                os.utime(path, (946684800, 946684800), follow_symlinks=False)
        try:
            payload.rename(site)
        except OSError:
            if not site.is_dir():
                raise
env_data = "PYTHONPATH="+str(site)+"\nPYTHONDONTWRITEBYTECODE=1\n"
with tempfile.NamedTemporaryFile(mode="w", dir=prepared, delete=False) as file:
    file.write(env_data)
os.replace(file.name, prepared / "env")

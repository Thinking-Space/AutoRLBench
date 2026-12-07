import errno
import fcntl
import hashlib
import http.client
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile


REVISION = "a5d9c3eaae98eebf6e3a0beb84e7e47cf72ae133"
IMAGE = "Ubuntu.qcow2"
IMAGE_SIZE = 24460197888
IMAGE_SHA256 = "6bf667a852b3c307f61d9f09c42559351f45e0607e428b4997becf534cf4d313"
ZIP_SIZE = 12273896463
ZIP_SHA256 = "b795b6cd4c69b252c1b4f10150a347795555032501b60fd031751ed09b896712"
CHUNK = 4 * 1024 * 1024
MAX_RETRIES = 40


def stream_digest(source, target=None):
    digest = hashlib.sha256()
    size = 0
    while block := source.read(CHUNK):
        if target is not None:
            target.write(block)
        digest.update(block)
        size += len(block)
    return size, digest.hexdigest()


def matches(path, size, sha256):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as source:
        return stream_digest(source) == (size, sha256)


class HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise ValueError("Expected an HTTPS redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def receive(opener, url, part, offset):
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = urllib.request.Request(url, headers=headers)
    with opener.open(request, timeout=120) as response:
        if response.status == 200:
            # A full response replaces any previous prefix.
            offset, stop = 0, ZIP_SIZE
        elif response.status == 206:
            span = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
            )
            if not span:
                raise ValueError("Missing or invalid Content-Range")
            start, end, total = map(int, span.groups())
            if start != offset or total != ZIP_SIZE or not start <= end < total:
                raise ValueError("Unexpected archive byte range")
            stop = end + 1
        else:
            raise ValueError(f"Unexpected download status {response.status}")
        with part.open("ab" if offset else "wb") as target:
            # Keep available bytes even if the next socket read times out.
            while block := response.read1(CHUNK):
                offset += len(block)
                if offset > stop:
                    raise ValueError("Archive response exceeds its expected length")
                target.write(block)


def download(part):
    endpoint = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    if urllib.parse.urlsplit(endpoint).scheme != "https":
        raise ValueError("HF_ENDPOINT must use HTTPS")
    url = f"{endpoint}/datasets/xlangai/ubuntu_osworld/resolve/{REVISION}/{IMAGE}.zip"
    opener = urllib.request.build_opener(HTTPSRedirect())
    last_error = None
    for attempt in range(MAX_RETRIES + 1):
        offset = part.stat().st_size if part.exists() else 0
        if attempt:
            time.sleep(min(attempt, 5))
        try:
            receive(opener, url, part, offset)
        except urllib.error.HTTPError as error:
            if error.code == 416 and offset:
                part.unlink()
            elif error.code not in (408, 429) and not 500 <= error.code < 600:
                raise
            error.close()
            last_error = error
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError) as error:
            last_error = error
        if part.exists() and part.stat().st_size == ZIP_SIZE:
            return
    raise RuntimeError("Archive download did not finish") from last_error


def ensure_archive(archive):
    if matches(archive, ZIP_SIZE, ZIP_SHA256):
        return
    archive.unlink(missing_ok=True)
    part = archive.with_suffix(".zip.part")
    if part.exists() and part.stat().st_size >= ZIP_SIZE:
        if matches(part, ZIP_SIZE, ZIP_SHA256):
            part.replace(archive)
            return
        part.unlink()
    download(part)
    if not matches(part, ZIP_SIZE, ZIP_SHA256):
        part.unlink(missing_ok=True)
        raise ValueError("Archive checksum mismatch")
    part.replace(archive)


def ensure_image(cache):
    image = cache / IMAGE
    marker = cache / ".complete"
    if marker.is_file() and matches(image, IMAGE_SIZE, IMAGE_SHA256):
        return image

    marker.unlink(missing_ok=True)
    archive = cache / (IMAGE + ".zip")
    ensure_archive(archive)
    part = cache / (IMAGE + ".part")
    try:
        with zipfile.ZipFile(archive) as package:
            member = package.getinfo(IMAGE)
            if member.file_size != IMAGE_SIZE:
                raise ValueError("Unexpected image size in archive")
            with package.open(member) as source, part.open("wb") as target:
                if stream_digest(source, target) != (IMAGE_SIZE, IMAGE_SHA256):
                    raise ValueError("Image checksum mismatch")
        part.replace(image)
    finally:
        part.unlink(missing_ok=True)
    marker.touch()
    archive.unlink()
    return image


def stage(image, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / IMAGE
        source = image.resolve(strict=True)
        try:
            os.link(source, staged)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            shutil.copyfile(source, staged)
        staged.replace(destination)


def main():
    root = os.environ.get("AUTORLBENCH_DATASETS") or "/autorlbench/datasets"
    cache = Path(root) / "xlangai__ubuntu_osworld"
    destination = Path(os.environ["AUTORLBENCH_WORKSPACE"]) / "assets" / IMAGE
    cache.mkdir(parents=True, exist_ok=True)
    # Concurrent prepares share the archive and image staging paths.
    directory = os.open(cache, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        stage(ensure_image(cache), destination)
    finally:
        os.close(directory)


if __name__ == "__main__":
    main()

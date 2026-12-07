#!/usr/bin/env python3
"""Download files from an OSWorld HF file-cache manifest into a local mirror."""

from __future__ import annotations

import argparse
import csv
import pathlib
import time

import requests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default="debug_artifacts/osworld_hf_file_cache/hf_manifest.tsv",
    )
    parser.add_argument("--dest", required=True, help="Local mirror root.")
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=300.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dest = pathlib.Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    failed: list[tuple[str, str]] = []
    for i, row in enumerate(rows, start=1):
        rel_path = row["rel_path"]
        url = row["hf_url"]
        target = dest / rel_path
        if target.exists() and target.stat().st_size > 0:
            print(f"[{i}/{len(rows)}] exists {rel_path}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        ok = False
        last_error = ""
        for attempt in range(1, args.retries + 1):
            try:
                print(f"[{i}/{len(rows)}] download {rel_path} attempt={attempt}")
                with requests.get(url, stream=True, timeout=args.timeout) as response:
                    response.raise_for_status()
                    tmp = target.with_suffix(target.suffix + ".tmp")
                    with tmp.open("wb") as out:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                out.write(chunk)
                    tmp.replace(target)
                ok = True
                break
            except Exception as exc:  # noqa: BLE001 - CLI should keep going.
                last_error = repr(exc)
                time.sleep(min(30, 2**attempt))
        if not ok:
            failed.append((rel_path, last_error))
            print(f"FAILED {rel_path}: {last_error}")

    if failed:
        fail_path = dest / "_failed_downloads.tsv"
        with fail_path.open("w", encoding="utf-8") as f:
            for rel_path, error in failed:
                f.write(f"{rel_path}\t{error}\n")
        print(f"{len(failed)} downloads failed; see {fail_path}")
        return 2
    print(f"downloaded/verified {len(rows)} files under {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

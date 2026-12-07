#!/usr/bin/env python3
"""Collect OSWorld HuggingFace file-cache assets used by benchmark tasks.

The output is a TSV manifest with the relative blob path preserved from
``ubuntu_osworld_file_cache/resolve/main/<rel_path>``.  Upload files to Azure
using this relative layout, then set ``OSWORLD_FILE_CACHE_AZURE_BASE_URL`` and
``OSWORLD_FILE_CACHE_AZURE_SAS_TOKEN`` for rollout.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import urllib.parse


HF_PREFIX = (
    "https://huggingface.co/datasets/xlangai/"
    "ubuntu_osworld_file_cache/resolve/main/"
)
URL_RE = re.compile(re.escape(HF_PREFIX) + r'([^\s"<>]+)')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--osworld-repo",
        default="3rd_party/Custom-OSWorld-Verified",
        help="Path to the Custom-OSWorld checkout.",
    )
    parser.add_argument(
        "--out",
        default="debug_artifacts/osworld_hf_file_cache/hf_manifest.tsv",
        help="Output TSV manifest path.",
    )
    parser.add_argument(
        "--task-list",
        default=None,
        help="Optional domain:example_id task list. If omitted, scan all Ubuntu examples.",
    )
    return parser.parse_args()


def _url_to_rel_path(url: str) -> str:
    rel = url.split(HF_PREFIX, 1)[1]
    rel = rel.rstrip("\\")
    rel = rel.split("#", 1)[0].split("?", 1)[0]
    return urllib.parse.unquote(rel)


def main() -> int:
    args = parse_args()
    repo = pathlib.Path(args.osworld_repo)
    roots = [repo / "desktop_env" / "controllers" / "setup.py"]
    if args.task_list:
        for line in pathlib.Path(args.task_list).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            domain, example_id = line.split(":", 1)
            roots.append(
                repo
                / "evaluation_examples"
                / "examples"
                / domain
                / f"{example_id}.json"
            )
    else:
        roots.append(repo / "evaluation_examples" / "examples")
    rows: dict[str, str] = {}
    for root in roots:
        files = [root] if root.is_file() else list(root.rglob("*.json"))
        for path in files:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for match in URL_RE.finditer(text):
                url = match.group(0).rstrip("\\")
                rel_path = _url_to_rel_path(url)
                rows[rel_path] = url

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write("domain\trel_path\thf_url\n")
        for rel_path, url in sorted(rows.items()):
            f.write(f"{rel_path.split('/', 1)[0]}\t{rel_path}\t{url}\n")

    print(f"wrote {len(rows)} unique OSWorld HF file-cache assets to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Populate the canonical helper cache at an immutable HF revision.

The existing helper does not expose a revision option. This task-local wrapper
fills a revision-specific cache first, then calls the unchanged helper. A warm
cache still has to match the complete asset manifest before training.
SPDX-License-Identifier: Apache-2.0
"""
import argparse
import importlib.util
import os
import shutil
from pathlib import Path

REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
REPO = "Qwen/Qwen3-1.7B"
ALLOWED_FILES = ('LICENSE', 'README.md', 'config.json', 'generation_config.json', 'merges.txt', 'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    helper_path = Path(os.environ["AUTORLBENCH_ENVIRONMENT"]) / "fetch_hf.py"
    spec = importlib.util.spec_from_file_location("task_fetch_hf", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    cache_as = "Qwen/Qwen3-1.7B-" + REVISION
    cache = helper.repo_cache_dir(REPO, "model", cache_as)
    if not cache.is_dir():
        from huggingface_hub import snapshot_download
        helper._force_disable_xet()
        staging = cache.with_name(cache.name + ".partial")
        if staging.exists():
            shutil.rmtree(staging)
        staging.parent.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=REPO, repo_type="model", revision=REVISION,
                          allow_patterns=list(ALLOWED_FILES), local_dir=str(staging), max_workers=8)
        os.replace(staging, cache)
    return helper.main(["--repo", REPO, "--cache-as", cache_as, "--dest", str(args.dest)])


if __name__ == "__main__":
    raise SystemExit(main())

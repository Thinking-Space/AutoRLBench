#!/usr/bin/env python3
"""Prepare the two pinned Search-R1 datasets in the shared asset cache."""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from fetch_hf import _force_disable_xet, materialize
from search_r1_datasets import search_r1_nq_hotpotqa, wiki18_e5


RECIPES = {
    "search_r1_nq_hotpotqa": search_r1_nq_hotpotqa,
    "wiki18_e5": wiki18_e5,
}
COMPLETE = ".autorlbench-complete"


def prepare_dataset(name: str, destination: Path, cache_root: Path) -> None:
    recipe = RECIPES[name]
    derived = cache_root / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    entry = derived / f"{name}-v{recipe.RECIPE_VERSION}"

    # The wiki recipe shares resumable downloads in a fixed scratch directory.
    # Serialize builds of a recipe even when several trials run concurrently.
    with (derived / f".{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = entry / COMPLETE
        if marker.is_file():
            print(f"[dataset] cache hit {entry}", flush=True)
        else:
            if entry.exists():
                raise RuntimeError(f"incomplete dataset cache, move it aside before retrying: {entry}")
            print(f"[dataset] building {entry.name}", flush=True)
            _force_disable_xet()
            with TemporaryDirectory(dir=derived, prefix=f".{entry.name}-") as temporary:
                staging = Path(temporary) / "data"
                staging.mkdir()
                recipe.build(staging)
                (staging / COMPLETE).write_text(f"{entry.name}\n", encoding="utf-8")
                staging.rename(entry)

    materialize(entry, destination)
    (destination / COMPLETE).unlink()
    print(f"[dataset] ready {destination}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, choices=RECIPES)
    parser.add_argument("--dest", required=True, type=Path)
    args = parser.parse_args()
    prepare_dataset(args.recipe, args.dest, Path(os.environ["AUTORLBENCH_DATASETS"]))


if __name__ == "__main__":
    main()

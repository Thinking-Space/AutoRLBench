"""Verify the fetched model using the private public-revision receipt.

SPDX-License-Identifier: Apache-2.0
"""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    private = Path(os.environ["AUTORLBENCH_ENVIRONMENT"]) / "private"
    sys.path.insert(0, str(private / "source_snapshot/experiment/pipeline"))
    from runtime_probe import verify_model_files
    result = verify_model_files(args.model)
    print(json.dumps({"model_id": result["model_id"],
                      "public_revision": result["public_revision"],
                      "verified_model_files": result["verified_file_count"]}))


if __name__ == "__main__":
    main()

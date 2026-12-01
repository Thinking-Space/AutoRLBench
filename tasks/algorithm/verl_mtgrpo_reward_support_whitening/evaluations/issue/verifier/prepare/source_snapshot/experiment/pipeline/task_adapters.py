"""Load workspace modules using the staged experiment interfaces.

SPDX-License-Identifier: Apache-2.0
"""
import importlib.util
import math
import os
from pathlib import Path


def _load(name):
    workspace = Path(os.environ["AUTORLBENCH_WORKSPACE"]).resolve(strict=True)
    path = workspace / "experiment" / (name + ".py")
    if path.is_symlink() or not path.is_file() or path.resolve(strict=True) != path:
        raise ValueError("repair adapter must be a regular workspace file")
    spec = importlib.util.spec_from_file_location("arlb_repair_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _matrix(value, response_mask, numeric=False):
    if not isinstance(value, (list, tuple)) or len(value) != len(response_mask):
        raise ValueError("adapter output batch dimensions disagree")
    for row, mask in zip(value, response_mask):
        if not isinstance(row, (list, tuple)) or len(row) != len(mask):
            raise ValueError("adapter output token dimensions disagree")
        for item, generated in zip(row, mask):
            if numeric:
                if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
                    raise ValueError("adapter advantages must be finite numbers")
            elif not isinstance(item, bool) or (item and not generated):
                raise ValueError("adapter mask must select original generated tokens")
    return value


def invoke_estimator(composed, response_mask, support, epsilon):
    result = _load("estimator").estimate(composed, response_mask, support, epsilon=epsilon)
    if not isinstance(result, dict):
        raise ValueError("estimator must return a dict")
    _matrix(result["advantages"], response_mask, numeric=True)
    _matrix(result["whitening_mask"], response_mask)
    for key in ("whitening_count", "whitening_mean", "whitening_variance"):
        if isinstance(result[key], bool) or not isinstance(result[key], (int, float)) or not math.isfinite(result[key]):
            raise ValueError("estimator statistics must be finite numbers")
    return result


def invoke_policy_mask(response_mask, support):
    return _matrix(_load("policy_mask").select_policy_loss_mask(response_mask, support), response_mask)

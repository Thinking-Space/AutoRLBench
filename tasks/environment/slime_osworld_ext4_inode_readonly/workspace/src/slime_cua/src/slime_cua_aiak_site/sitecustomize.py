"""Install pinned-AIAK import shims in opted-in OV2 Slime processes.

The launcher prepends this directory to ``PYTHONPATH`` for the Ray job runtime
and sets ``SLIME_CUA_ENABLE_AIAK_SHIMS=1`` there.  Ray control-plane and idle
prestarted-worker processes inherit the path but not the opt-in flag, so they
do not import PyTorch/Megatron during interpreter startup.  Transformer Engine
2.2 probes companion wheels with ``python -m pip show``; those subprocesses
inherit the flag and are excluded explicitly to prevent recursive bootstrap.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys


def _is_pip_probe() -> bool:
    try:
        cmdline = Path("/proc/self/cmdline").read_bytes().split(b"\0")
    except OSError:
        cmdline = []
    argv0 = str(sys.argv[0]).replace("\\", "/")
    return (
        (b"-m" in cmdline and b"pip" in cmdline)
        or argv0.endswith("/pip/__main__.py")
        or argv0.endswith("/bin/pip")
        or argv0.endswith("/bin/pip3")
    )


if os.environ.get("SLIME_CUA_ENABLE_AIAK_SHIMS") == "1" and not _is_pip_probe():
    # The external OV2 engine and the trainer-side lightweight SGLang schema
    # are pinned to 0.5.2.  That version predates this managed-engine-only
    # constant, while Slime imports it unconditionally.  External mode never
    # exercises CUDA-graph offload, so provide only the stable wire tag rather
    # than dirtying the commit-pinned Slime source tree.
    try:
        import sglang.srt.constants as _sglang_constants

        if not hasattr(_sglang_constants, "GPU_MEMORY_TYPE_CUDA_GRAPH"):
            _sglang_constants.GPU_MEMORY_TYPE_CUDA_GRAPH = "cuda_graph"
    except ImportError:
        pass

    from slime_cua.polar.ov2_slime import _install_aiak_megatron_import_shims

    _install_aiak_megatron_import_shims()

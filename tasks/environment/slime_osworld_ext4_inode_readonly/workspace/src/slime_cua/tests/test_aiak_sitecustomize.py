from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def test_sitecustomize_runs_before_a_module_level_megatron_import(tmp_path) -> None:
    fake_megatron = tmp_path / "megatron" / "core"
    fake_megatron.mkdir(parents=True)
    (tmp_path / "megatron" / "__init__.py").write_text("", encoding="utf-8")
    (fake_megatron / "__init__.py").write_text("", encoding="utf-8")
    (fake_megatron / "config.py").write_text("", encoding="utf-8")
    (fake_megatron / "utils.py").write_text("def unwrap_model(x): return x\n", encoding="utf-8")
    (fake_megatron / "tensor_parallel.py").write_text(
        "def model_parallel_cuda_manual_seed(seed, te_rng_tracker=False, inference_rng_tracker=False): return (seed, te_rng_tracker, inference_rng_tracker)\n",
        encoding="utf-8",
    )
    training = tmp_path / "megatron" / "training"
    training.mkdir()
    (training / "__init__.py").write_text("", encoding="utf-8")
    (training / "utils.py").write_text("def unwrap_model(x): return x\n", encoding="utf-8")

    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["SLIME_CUA_ENABLE_AIAK_SHIMS"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(root / "src" / "slime_cua_aiak_site"),
            str(root / "src"),
            str(tmp_path),
        ]
    )
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from megatron.core.config import set_experimental_flag; "
                "import megatron.core.utils as u; "
                "assert callable(u.unwrap_model); "
                "set_experimental_flag(False); "
                "from megatron.core import tensor_parallel as tp; "
                "assert tp.model_parallel_cuda_manual_seed(7, False, False, False) == (7, False, False); "
                "print('SITE_SHIM_OK')"
            ),
        ],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert probe.stdout.strip() == "SITE_SHIM_OK"


def test_sitecustomize_is_inert_without_explicit_opt_in(tmp_path) -> None:
    fake_pkg = tmp_path / "slime_cua" / "polar"
    fake_pkg.mkdir(parents=True)
    (tmp_path / "slime_cua" / "__init__.py").write_text("", encoding="utf-8")
    (fake_pkg / "__init__.py").write_text("", encoding="utf-8")
    (fake_pkg / "ov2_slime.py").write_text(
        "raise RuntimeError('sitecustomize imported OV2 shim without opt-in')\n",
        encoding="utf-8",
    )

    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env.pop("SLIME_CUA_ENABLE_AIAK_SHIMS", None)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root / "src" / "slime_cua_aiak_site"), str(tmp_path)]
    )
    probe = subprocess.run(
        [sys.executable, "-c", "print('SITE_SHIM_SKIPPED')"],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert probe.stdout.strip() == "SITE_SHIM_SKIPPED"


def test_grpo_launcher_scopes_aiak_shim_to_ray_job_runtime() -> None:
    root = Path(__file__).resolve().parents[1]
    launcher = (root / "scripts" / "polar" / "run_osworld_slime_grpo.sh").read_text(encoding="utf-8")
    unset_at = launcher.index("unset SLIME_CUA_ENABLE_AIAK_SHIMS")
    ray_start_at = launcher.index('"${RAY_BIN}" start --head')
    assert unset_at < ray_start_at
    assert r'\"SLIME_CUA_ENABLE_AIAK_SHIMS\": \"1\"' in launcher


def test_opted_in_sitecustomize_shims_sglang_052_cuda_graph_constant() -> None:
    root = Path(__file__).resolve().parents[1]
    source = (root / "src" / "slime_cua_aiak_site" / "sitecustomize.py").read_text(encoding="utf-8")
    assert 'GPU_MEMORY_TYPE_CUDA_GRAPH = "cuda_graph"' in source

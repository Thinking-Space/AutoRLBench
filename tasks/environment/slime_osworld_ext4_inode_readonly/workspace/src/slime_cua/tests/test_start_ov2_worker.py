from pathlib import Path


def test_worker_derives_sglang_max_pixels_from_checkpoint() -> None:
    root = Path(__file__).resolve().parents[1]
    launcher = (root / "scripts" / "polar" / "start_ov2_worker.sh").read_text(encoding="utf-8")

    assert 'PREPROCESSOR_CONFIG="${MODEL_PATH}/preprocessor_config.json"' in launcher
    assert 'config.get("max_pixels")' in launcher
    assert '--env SGLANG_MAX_PIXELS="${SGLANG_MAX_PIXELS}"' in launcher
    assert "SGLANG_MAX_PIXELS=4000000" not in launcher
    assert 'GPU_INDICES=("${GPU}")' in launcher
    assert 'nvidia-smi -i "$i" --query-compute-apps=pid' in launcher

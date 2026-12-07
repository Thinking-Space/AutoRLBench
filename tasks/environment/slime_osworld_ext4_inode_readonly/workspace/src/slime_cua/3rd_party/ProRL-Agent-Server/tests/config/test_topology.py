from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from polar.config import TopologyConfig


def _write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data))
    return path


def test_topology_defaults_public_urls_and_rollout_url(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path / "topology.yaml",
        {
            "rollout": {
                "host": "0.0.0.0",
                "port": 8080,
            },
            "gateway": {
                "nodes": [
                    {
                        "id": "node-a",
                        "host": "0.0.0.0",
                        "port": 8100,
                    }
                ],
            },
        },
    )

    topology = TopologyConfig.load(path)

    assert topology.rollout.public_url == "http://127.0.0.1:8080"
    assert topology.gateway.nodes[0].public_url == "http://127.0.0.1:8100"
    assert topology.gateway.rollout_server_url == topology.rollout.public_url


def test_topology_rejects_unknown_keys(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path / "topology.yaml",
        {
            "rollout": {"unexpected": True},
            "gateway": {
                "nodes": [
                    {
                        "id": "node-a",
                        "public_url": "http://127.0.0.1:8100",
                    }
                ],
            },
        },
    )

    with pytest.raises(ValueError, match="unexpected"):
        TopologyConfig.load(path)


def test_select_gateway_requires_node_id_for_multi_node_topology(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path / "topology.yaml",
        {
            "gateway": {
                "nodes": [
                    {"id": "node-a", "public_url": "http://127.0.0.1:8100"},
                    {"id": "node-b", "public_url": "http://127.0.0.1:8101"},
                ],
            },
        },
    )
    topology = TopologyConfig.load(path)

    with pytest.raises(ValueError, match="--node-id"):
        topology.select_gateway_node()

    assert topology.select_gateway_node("node-b").port == 8081


def test_inference_block_selects_engine_and_base_url(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path / "topology.yaml",
        {
            "gateway": {
                "nodes": [
                    {
                        "id": "node-a",
                        "public_url": "http://127.0.0.1:8100",
                        "inference": {"engine": "vllm", "base_url": "http://127.0.0.1:8000"},
                    }
                ],
            },
        },
    )
    node = TopologyConfig.load(path).gateway.nodes[0]
    assert node.engine == "vllm"
    assert node.inference_base_url == "http://127.0.0.1:8000"


def test_inference_engine_defaults_to_sglang(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path / "topology.yaml",
        {
            "gateway": {
                "nodes": [
                    {
                        "id": "node-a",
                        "public_url": "http://127.0.0.1:8100",
                        "inference": {"base_url": "http://127.0.0.1:8000"},
                    }
                ],
            },
        },
    )
    node = TopologyConfig.load(path).gateway.nodes[0]
    assert node.engine == "sglang"


def test_inference_defaults_when_block_omitted(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path / "topology.yaml",
        {"gateway": {"nodes": [{"id": "node-a", "public_url": "http://127.0.0.1:8100"}]}},
    )
    node = TopologyConfig.load(path).gateway.nodes[0]
    assert node.engine == "sglang"
    assert node.inference_base_url == "http://127.0.0.1:8000"


def test_invalid_inference_engine_is_rejected(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path / "topology.yaml",
        {
            "gateway": {
                "nodes": [
                    {
                        "id": "node-a",
                        "public_url": "http://127.0.0.1:8100",
                        "inference": {"engine": "tgi", "base_url": "http://127.0.0.1:8000"},
                    }
                ],
            },
        },
    )
    with pytest.raises(ValueError):
        TopologyConfig.load(path)


def test_invalid_inference_base_url_is_rejected(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path / "topology.yaml",
        {
            "gateway": {
                "nodes": [
                    {
                        "id": "node-a",
                        "public_url": "http://127.0.0.1:8100",
                        "inference": {"engine": "vllm", "base_url": "not-a-url"},
                    }
                ],
            },
        },
    )
    with pytest.raises(ValueError, match="inference.base_url"):
        TopologyConfig.load(path)


def test_legacy_sglang_block_is_rejected(tmp_path: Path) -> None:
    # No backward compatibility: the old `sglang:` block is now an unknown key.
    path = _write_yaml(
        tmp_path / "topology.yaml",
        {
            "gateway": {
                "nodes": [
                    {
                        "id": "node-a",
                        "public_url": "http://127.0.0.1:8100",
                        "sglang": {"base_url": "http://127.0.0.1:8000"},
                    }
                ],
            },
        },
    )
    with pytest.raises(ValueError, match="sglang"):
        TopologyConfig.load(path)


def test_duplicate_gateway_node_ids_are_rejected(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path / "topology.yaml",
        {
            "gateway": {
                "nodes": [
                    {"id": "node-a", "public_url": "http://127.0.0.1:8100"},
                    {"id": "node-a", "public_url": "http://127.0.0.1:8101"},
                ],
            },
        },
    )

    with pytest.raises(ValueError, match="Duplicate gateway node id"):
        TopologyConfig.load(path)


def _balancer_topology(tmp_path: Path, **rollout) -> Path:
    return _write_yaml(
        tmp_path / "topology.yaml",
        {
            "rollout": {"host": "0.0.0.0", "port": 8080, **rollout},
            "gateway": {"nodes": [{"id": "node-a", "max_run_workers": 16}]},
        },
    )


def test_balancer_mode_defaults_to_unset_and_legacy_scheduler(tmp_path: Path, monkeypatch) -> None:
    from polar.rollout.server import _build_scheduler

    monkeypatch.delenv("POLAR_ROLLOUT_BALANCER_MODE", raising=False)
    monkeypatch.delenv("POLAR_ROLLOUT_BALANCER_PROJECTED_EXTRA_ADMISSION", raising=False)
    topology = TopologyConfig.load(_balancer_topology(tmp_path))
    assert topology.rollout.balancer_mode is None
    assert topology.rollout.balancer_projected_extra_admission is None
    scheduler = _build_scheduler(topology)
    assert scheduler.mode == "legacy" and not scheduler.projected


def test_balancer_mode_from_topology_and_env_override(tmp_path: Path, monkeypatch) -> None:
    from polar.rollout.server import _build_scheduler

    monkeypatch.delenv("POLAR_ROLLOUT_BALANCER_MODE", raising=False)
    topology = TopologyConfig.load(
        _balancer_topology(
            tmp_path, balancer_mode="projected", balancer_projected_extra_admission=2,
        )
    )
    scheduler = _build_scheduler(topology)
    assert scheduler.projected and scheduler._projected_extra_admission == 2
    monkeypatch.setenv("POLAR_ROLLOUT_BALANCER_MODE", "legacy")
    assert _build_scheduler(topology).mode == "legacy"


def test_balancer_mode_rejects_unknown_values(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        TopologyConfig.load(_balancer_topology(tmp_path, balancer_mode="fastest"))
    with pytest.raises(ValueError):
        TopologyConfig.load(_balancer_topology(tmp_path, balancer_projected_extra_admission=-1))

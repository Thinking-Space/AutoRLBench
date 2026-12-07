from types import SimpleNamespace
from pathlib import Path

from slime.backends.sglang_utils import sglang_engine


class _Response:
    def raise_for_status(self):
        return None


def _engine(*, mixed: bool):
    engine = sglang_engine.SGLangEngine.__new__(sglang_engine.SGLangEngine)
    engine.node_rank = 0
    engine.server_host = "127.0.0.1"
    engine.server_port = 30001
    engine.args = SimpleNamespace(polar_allow_mixed_policy_episode=mixed)
    return engine


def test_mixed_policy_pause_drains_instead_of_aborting(monkeypatch) -> None:
    calls = []

    def post(url, *, json, timeout):
        calls.append((url, json, timeout))
        return _Response()

    monkeypatch.setattr(sglang_engine.requests, "post", post)
    _engine(mixed=True).pause_generation()

    assert calls == [
        (
            "http://127.0.0.1:30001/pause_generation",
            {"abort_all_requests": False},
            1800.0,
        )
    ]


def test_default_pause_preserves_legacy_abort(monkeypatch) -> None:
    payloads = []

    def post(_url, *, json, timeout):
        payloads.append((json, timeout))
        return _Response()

    monkeypatch.setattr(sglang_engine.requests, "post", post)
    _engine(mixed=False).pause_generation()

    assert payloads == [({"abort_all_requests": True}, 1800.0)]


def test_pinned_sglang_patch_closes_gate_and_cancellation_races() -> None:
    root = Path(__file__).resolve().parents[2]
    patch = (
        root / "scripts/polar/patch_ov2_sglang_graceful_pause.py"
    ).read_text()
    assert "await self.model_update_lock.acquire_reader()" in patch
    assert "reader_acquired = True" in patch
    assert "await asyncio.shield(" in patch
    assert "async with self.model_update_lock.writer_lock" in patch
    assert "abort_all_requests=abort_all_requests" in patch


def test_router_health_is_update_aware_and_checks_data_plane() -> None:
    root = Path(__file__).resolve().parents[2]
    launcher = (
        root / "scripts/polar/start_scalecua_frontier_router_relay.sh"
    ).read_text()
    patch = (
        root / "scripts/polar/patch_ov2_sglang_graceful_pause.py"
    ).read_text()
    assert "--health-check-endpoint /health_update_aware" in launcher
    assert '@app.get(\"/health_update_aware\")' in patch
    assert r'update_aware = request.url.path == \"/health_update_aware\"' in patch
    assert "if update_aware and _global_state.tokenizer_manager.is_pause" in patch
    # The new route decorates the existing generate-based health handler; it
    # does not replace the normal-path probe with a metadata-only endpoint.
    assert '@app.get(\"/health_generate\")' in patch
    assert "async def health_generate(request: Request) -> Response" in patch
    # A check racing with pause must be cancelled and awaited so it cannot
    # leak the model-update reader lock.
    assert "tokenizer_manager.abort_request(rid)" in patch
    assert "await asyncio.gather(task, return_exceptions=True)" in patch


def test_weight_version_commits_after_all_chunks_before_resume() -> None:
    root = Path(__file__).resolve().parents[2]
    source = (
        root
        / "slime/slime/backends/megatron_utils/update_weight/"
        "update_weight_from_distributed.py"
    ).read_text()
    update = source[source.index("    def update_weights(self) -> None:") :]
    assert update.index("self._send_weights(pbar)") < update.index(
        "engine.commit_weight_version.remote("
    )
    assert update.index("engine.commit_weight_version.remote(") < update.index(
        "if not mixed_policy_episode:"
    )
    assert update.index("if not mixed_policy_episode:") < update.index(
        "engine.continue_generation.remote()"
    )
    bucket = source[source.index("    def _update_bucket_weights_from_distributed(") :]
    assert "self._model_update_groups,\n                None," in bucket
    assert "finally:" in bucket
    assert "self.rollout_engine_lock.release.remote()" in bucket

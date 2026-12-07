from __future__ import annotations

from polar.gateway.dispatcher import SessionDispatcher


def test_init_cooldown_preserves_historical_default(monkeypatch) -> None:
    monkeypatch.delenv("POLAR_GATEWAY_INIT_COOLDOWN_SECONDS", raising=False)
    dispatcher = SessionDispatcher(
        max_init_workers=1,
        max_run_workers=16,
        max_postrun_workers=4,
    )
    assert dispatcher.init_cooldown_seconds == 60.0


def test_init_cooldown_can_be_removed_for_dedicated_d64(monkeypatch) -> None:
    monkeypatch.setenv("POLAR_GATEWAY_INIT_COOLDOWN_SECONDS", "0")
    dispatcher = SessionDispatcher(
        max_init_workers=1,
        max_run_workers=16,
        max_postrun_workers=4,
    )
    assert dispatcher.init_cooldown_seconds == 0.0


def test_negative_init_cooldown_is_clamped(monkeypatch) -> None:
    monkeypatch.setenv("POLAR_GATEWAY_INIT_COOLDOWN_SECONDS", "-5")
    dispatcher = SessionDispatcher(
        max_init_workers=1,
        max_run_workers=16,
        max_postrun_workers=4,
    )
    assert dispatcher.init_cooldown_seconds == 0.0

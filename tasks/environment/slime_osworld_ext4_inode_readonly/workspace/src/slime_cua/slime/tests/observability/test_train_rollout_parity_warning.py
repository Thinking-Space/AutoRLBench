import logging

import pytest

from slime.observability.train_metric_utils import check_train_rollout_logprob_abs_diff


def test_production_parity_breach_warns_and_continues(caplog):
    with caplog.at_level(logging.WARNING):
        check_train_rollout_logprob_abs_diff(
            0.2,
            warning_threshold=0.1,
            ci_test=False,
            ci_threshold=0.1,
        )
    assert "continuing training" in caplog.text


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_production_nonfinite_parity_warns_and_continues(value, caplog):
    with caplog.at_level(logging.WARNING):
        check_train_rollout_logprob_abs_diff(
            value,
            warning_threshold=0.1,
            ci_test=False,
            ci_threshold=0.1,
        )
    assert "non-finite" in caplog.text


@pytest.mark.parametrize("value", [0.2, float("nan"), float("inf"), -float("inf")])
def test_explicit_ci_parity_gate_remains_fatal(value):
    with pytest.raises(AssertionError, match="CI gate failed"):
        check_train_rollout_logprob_abs_diff(
            value,
            warning_threshold=0.1,
            ci_test=True,
            ci_threshold=0.1,
        )


def test_parity_below_threshold_is_silent(caplog):
    with caplog.at_level(logging.WARNING):
        check_train_rollout_logprob_abs_diff(
            0.05,
            warning_threshold=0.1,
            ci_test=False,
            ci_threshold=0.1,
        )
    assert not caplog.records

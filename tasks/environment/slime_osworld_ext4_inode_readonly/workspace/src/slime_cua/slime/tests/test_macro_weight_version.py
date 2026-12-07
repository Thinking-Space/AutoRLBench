from slime.backends.megatron_utils.update_weight import (
    next_logical_weight_version,
)


def _sequence(*, start: int, interval: int, transport_start: int, count: int):
    version = transport_start
    published = False
    output = []
    for _ in range(count):
        version, published = next_logical_weight_version(
            version,
            has_published=published,
            start_rollout_id=start,
            update_weights_interval=interval,
        )
        output.append(version)
    return output


def test_five_step_macro_publishes_logical_policy_versions() -> None:
    assert _sequence(start=0, interval=5, transport_start=0, count=3) == [1, 6, 11]


def test_resume_relabels_first_fresh_serving_push_from_rollout_id() -> None:
    # A new serving process may start at transport version zero (or inherit a
    # stale CLI start value); the first full push is authoritatively the policy
    # loaded at start_rollout_id.
    assert _sequence(start=10, interval=5, transport_start=99, count=2) == [11, 16]

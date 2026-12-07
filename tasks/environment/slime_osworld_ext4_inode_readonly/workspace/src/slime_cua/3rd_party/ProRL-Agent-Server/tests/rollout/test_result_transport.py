"""CPU-only exact-data/corruption tests for the opt-in result codec."""

import copy
import gzip
import hashlib
import json
import math
import random
import string

import pytest

from polar.rollout.result_transport import BulkTransportError, pack_session, unpack_session


def session_payload(image_size=80_000, traces=4):
    rng = random.Random(13)
    data = "data:image/png;base64," + "".join(
        rng.choices(string.ascii_letters + string.digits, k=image_size)
    )
    return {
        "task_id": "testrun_task1",
        "session_id": "sample1",
        "status": "COMPLETED",
        "error": None,
        "timing": {"run_ms": 1.002},
        "metadata": {"none": None, "empty": "", "unicode": "\u2603"},
        "trajectory": {
            "status": "COMPLETED",
            "error": None,
            "metadata": {"outcome_reward": 0.0},
            "traces": [
                {
                    "prompt_ids": [1, 9007199254740997],
                    "response_ids": [5, 8, 9],
                    "response_logprobs": [-0.0, -1.7976931348623157e308, -5e-324],
                    "loss_mask": [0, 1, 1],
                    "reward": -0.12345678901234568,
                    "metadata": {"images": [data, data, "", "other\r\n\ud800"]},
                    "response_messages": [{"role": "assistant", "content": "done"}],
                }
                for _ in range(traces)
            ],
        },
    }


def test_actual_gzip_roundtrip_all_fields_and_reduction():
    payload = session_payload()
    before = copy.deepcopy(payload)
    original = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode()
    envelope = pack_session(payload)
    wire = gzip.compress(json.dumps(envelope, ensure_ascii=True, separators=(",", ":")).encode())
    restored = unpack_session(json.loads(gzip.decompress(wire)), "testrun_task1", "sample1")
    assert restored == before == payload
    assert json.dumps(restored, sort_keys=True) == json.dumps(payload, sort_keys=True)
    assert math.copysign(1, restored["trajectory"]["traces"][0]["response_logprobs"][0]) == -1
    assert len(envelope["images"]) == 3
    assert len(wire) < len(gzip.compress(original)) / 4


def test_missing_null_empty_and_mixed_images_preserved_without_coercion():
    payload = session_payload(8, 1)
    payload["trajectory"]["traces"] += [
        {},
        {"metadata": {}},
        {"metadata": {"images": None}},
        {"metadata": {"images": []}},
        {"metadata": {"images": [None, "x", 8]}},
        {"metadata": {"images": "not-a-list"}},
    ]
    restored = unpack_session(pack_session(payload), payload["task_id"], payload["session_id"])
    assert json.dumps(restored) == json.dumps(payload)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda e: e.update(schema_version=3),
        lambda e: e.update(schema_version=True),
        lambda e: e.update(extra="no"),
        lambda e: e.pop("payload_sha256"),
        lambda e: e.update(task_id="wrong"),
        lambda e: e["payload"].update(session_id="wrong"),
        lambda e: e["images"][0].update(data="corrupt"),
        lambda e: e["images"].append(copy.deepcopy(e["images"][0])),
        lambda e: e["image_slots"].append(copy.deepcopy(e["image_slots"][0])),
        lambda e: e["image_slots"].pop(),
        lambda e: e["image_slots"][0]["hashes"].append("f" * 64),
        lambda e: e["image_slots"][0].update(
            path=["trajectory", "traces", -1, "metadata", "images"]
        ),
        lambda e: e["image_slots"][0].update(
            path=["trajectory", "traces", True, "metadata", "images"]
        ),
        lambda e: e["image_slots"][0].update(hashes=[]),
        lambda e: e["images"].append(
            {"sha256": hashlib.sha256(b"unused").hexdigest(), "data": "unused"}
        ),
        lambda e: e["payload"]["trajectory"]["traces"][0]["metadata"].update(images=["inline"]),
        lambda e: e["payload"]["trajectory"]["traces"][0].update(loss_mask=[1, 1, 1]),
    ],
)
def test_fail_closed_corrupt_unknown_duplicate_missing_extra(mutation):
    envelope = pack_session(session_payload(10, 2))
    mutation(envelope)
    with pytest.raises(BulkTransportError):
        unpack_session(envelope, "testrun_task1", "sample1")


def test_bounds_cover_wire_overhead_and_expansion_before_materializing():
    payload = session_payload(8, 1)
    with pytest.raises(BulkTransportError, match="byte limit"):
        pack_session(payload, max_session_bytes=100)
    envelope = pack_session(session_payload(1500, 1))
    # Small transmitted reference list would inflate into a ~15 MB restored list.
    envelope["image_slots"][0]["hashes"] = [envelope["images"][0]["sha256"]] * 10_000
    with pytest.raises(BulkTransportError, match="Restored JSON byte limit"):
        unpack_session(envelope, "testrun_task1", "sample1", max_session_bytes=2_000_000)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), object(), (1, 2), {1: "bad"}])
def test_non_json_data_is_not_coerced(bad):
    payload = session_payload(8, 1)
    payload["bad"] = bad
    with pytest.raises(BulkTransportError):
        pack_session(payload)


def test_legacy_stripped_json_can_roundtrip_as_data_without_invented_fields():
    payload = session_payload(8, 1)
    del payload["trajectory"]["status"]
    del payload["trajectory"]["error"]
    assert unpack_session(pack_session(payload), "testrun_task1", "sample1") == payload

"""Strict, lossless, opt-in v2 session-result transport.

Only nonempty lists of strings at ``trajectory.traces[*].metadata.images``
are replaced. Everything else (including absent/null/empty/mixed image fields)
is preserved as JSON data, without model coercion or image decoding. SHA256
checks detect corruption, not an untrusted server; this protocol needs a trusted
transport. Canonical JSON uses sorted keys, ASCII escapes, and finite numbers.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re

DEFAULT_MAX_SESSION_BYTES = 256 * 1024 * 1024
_MAX_DEPTH = 128
_MAX_NODES = 2_000_000
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_ENVELOPE_KEYS = {
    "schema_version",
    "task_id",
    "session_id",
    "payload_sha256",
    "payload",
    "images",
    "image_slots",
}


class BulkTransportError(ValueError):
    """Fatal protocol/data error. Never silently fall back to another schema."""


def _validate_json(value: object) -> None:
    active: set[int] = set()
    count = 0

    def walk(item: object, depth: int) -> None:
        nonlocal count
        count += 1
        if depth > _MAX_DEPTH or count > _MAX_NODES:
            raise BulkTransportError("JSON nesting or node limit exceeded")
        kind = type(item)
        if item is None or kind in (str, bool, int):
            return
        if kind is float:
            if not math.isfinite(item):
                raise BulkTransportError("Non-finite JSON number")
            return
        if kind not in (dict, list):
            raise BulkTransportError("Non-JSON value")
        if id(item) in active:
            raise BulkTransportError("Cyclic JSON value")
        active.add(id(item))
        if kind is dict:
            if any(type(key) is not str for key in item):
                raise BulkTransportError("JSON object keys must be strings")
            children = item.values()
        else:
            children = item
        for child in children:
            walk(child, depth + 1)
        active.remove(id(item))

    walk(value, 0)


def canonical_json_digest(value: object, max_bytes: int) -> tuple[int, str]:
    """Return canonical byte size/hash, rejecting invalid/oversized JSON data."""
    if type(max_bytes) is not int or max_bytes <= 0:
        raise BulkTransportError("max_session_bytes must be a positive integer")
    _validate_json(value)
    digest = hashlib.sha256()
    size = 0
    encoder = json.JSONEncoder(
        sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    # Keep streaming bounds, but do not cross into hashlib once per scalar
    # token. Under concurrent episode decodes those tiny updates contend with
    # the large image updates that release the GIL. ASCII canonical chunks
    # have byte length equal to character length; concatenation preserves the
    # exact byte stream and digest. Large strings bypass the small buffer so
    # we never join an entire image/JSON document into another large string.
    pending: list[str] = []
    pending_size = 0
    block_size = 64 * 1024

    def flush() -> None:
        nonlocal pending_size
        if pending:
            digest.update("".join(pending).encode("ascii"))
            pending.clear()
            pending_size = 0

    try:
        for chunk in encoder.iterencode(value):
            chunk_size = len(chunk)
            size += chunk_size
            if size > max_bytes:
                raise BulkTransportError("JSON byte limit exceeded")
            if chunk_size >= block_size:
                flush()
                digest.update(chunk.encode("ascii"))
            else:
                pending.append(chunk)
                pending_size += chunk_size
                if pending_size >= block_size:
                    flush()
        flush()
    except (ValueError, OverflowError, RecursionError) as exc:
        if isinstance(exc, BulkTransportError):
            raise
        raise BulkTransportError("Invalid JSON encoding") from exc
    return size, digest.hexdigest()


def _identity(payload: dict) -> tuple[str, str]:
    if type(payload) is not dict:
        raise BulkTransportError("Session payload must be an object")
    task_id, session_id = payload.get("task_id"), payload.get("session_id")
    if type(task_id) is not str or not task_id or type(session_id) is not str or not session_id:
        raise BulkTransportError("Missing session identity")
    return task_id, session_id


def _image_fields(payload: dict):
    trajectory = payload.get("trajectory")
    if type(trajectory) is not dict or type(trajectory.get("traces")) is not list:
        return
    for index, trace in enumerate(trajectory["traces"]):
        if type(trace) is not dict or type(trace.get("metadata")) is not dict:
            continue
        metadata = trace["metadata"]
        if "images" in metadata:
            yield index, metadata


def _eligible(images: object) -> bool:
    return type(images) is list and bool(images) and all(type(x) is str for x in images)


def _image_digest(data: str) -> str:
    # No base64 decoding/re-encoding, Unicode normalization, or URL interpretation.
    return hashlib.sha256(data.encode("utf-8", errors="surrogatepass")).hexdigest()


def pack_session(payload: dict, *, max_session_bytes: int = DEFAULT_MAX_SESSION_BYTES) -> dict:
    """Build a v2 envelope; never mutate the caller's session data."""
    task_id, session_id = _identity(payload)
    _, digest = canonical_json_digest(payload, max_session_bytes)
    # JSON trees may contain repeated Python container references. Copy each
    # occurrence independently so replacing a slot cannot erase another slot.
    def tree_copy(value):
        if type(value) is dict:
            return {key: tree_copy(item) for key, item in value.items()}
        if type(value) is list:
            return [tree_copy(item) for item in value]
        return value
    reduced = tree_copy(payload)
    images: dict[str, str] = {}
    slots = []
    for index, metadata in _image_fields(reduced):
        if not _eligible(metadata["images"]):
            continue
        hashes = []
        for data in metadata["images"]:
            image_hash = _image_digest(data)
            if image_hash in images and images[image_hash] != data:
                raise BulkTransportError("Image hash collision")
            images[image_hash] = data
            hashes.append(image_hash)
        metadata["images"] = []
        slots.append(
            {"path": ["trajectory", "traces", index, "metadata", "images"], "hashes": hashes}
        )
    envelope = {
        "schema_version": 2,
        "task_id": task_id,
        "session_id": session_id,
        "payload_sha256": digest,
        "payload": reduced,
        "images": [{"sha256": key, "data": value} for key, value in images.items()],
        "image_slots": slots,
    }
    canonical_json_digest(envelope, max_session_bytes)
    return envelope


def unpack_session(
    envelope: dict,
    expected_task_id: str,
    expected_session_id: str,
    *,
    max_session_bytes: int = DEFAULT_MAX_SESSION_BYTES,
) -> dict:
    """Strictly validate and reconstruct one session, including expansion bounds."""
    canonical_json_digest(envelope, max_session_bytes)
    if type(envelope) is not dict or set(envelope) != _ENVELOPE_KEYS:
        raise BulkTransportError("Unknown or incomplete bulk envelope")
    if type(envelope["schema_version"]) is not int or envelope["schema_version"] != 2:
        raise BulkTransportError("Unsupported bulk schema version")
    if (envelope["task_id"], envelope["session_id"]) != (expected_task_id, expected_session_id):
        raise BulkTransportError("Envelope identity mismatch")
    payload = envelope["payload"]
    if _identity(payload) != (expected_task_id, expected_session_id):
        raise BulkTransportError("Payload identity mismatch")
    if type(envelope["payload_sha256"]) is not str or not _DIGEST.fullmatch(
        envelope["payload_sha256"]
    ):
        raise BulkTransportError("Malformed payload hash")
    if type(envelope["images"]) is not list or type(envelope["image_slots"]) is not list:
        raise BulkTransportError("Invalid image table or slots")
    table: dict[str, str] = {}
    encoded_sizes: dict[str, int] = {}
    for entry in envelope["images"]:
        if type(entry) is not dict or set(entry) != {"sha256", "data"}:
            raise BulkTransportError("Malformed image entry")
        key, data = entry["sha256"], entry["data"]
        if type(key) is not str or not _DIGEST.fullmatch(key) or type(data) is not str:
            raise BulkTransportError("Malformed image hash/data")
        if key in table:
            raise BulkTransportError("Duplicate image hash")
        if _image_digest(data) != key:
            raise BulkTransportError("Image hash mismatch")
        table[key] = data
        encoded_sizes[key] = len(json.dumps(data, ensure_ascii=True).encode("ascii"))
    fields = dict(_image_fields(payload))
    if any(_eligible(metadata["images"]) for metadata in fields.values()):
        raise BulkTransportError("Unencoded image slot")
    base_size, _ = canonical_json_digest(payload, max_session_bytes)
    expanded_size = base_size
    seen: set[int] = set()
    used: set[str] = set()
    validated_slots: list[tuple[int, list[str]]] = []
    for slot in envelope["image_slots"]:
        if type(slot) is not dict or set(slot) != {"path", "hashes"}:
            raise BulkTransportError("Malformed image slot")
        path, hashes = slot["path"], slot["hashes"]
        if (
            type(path) is not list
            or len(path) != 5
            or path[:2] != ["trajectory", "traces"]
            or path[3:] != ["metadata", "images"]
            or type(path[2]) is not int
        ):
            raise BulkTransportError("Unknown image slot path")
        index = path[2]
        if index in seen:
            raise BulkTransportError("Duplicate image slot")
        if index not in fields or fields[index]["images"] != []:
            raise BulkTransportError("Missing or nonempty image slot target")
        if type(hashes) is not list or not hashes:
            raise BulkTransportError("Empty or invalid image references")
        for key in hashes:
            if type(key) is not str or key not in table:
                raise BulkTransportError("Missing image hash")
            expanded_size += encoded_sizes[key]
            if expanded_size > max_session_bytes:
                raise BulkTransportError("Restored JSON byte limit exceeded")
            used.add(key)
        expanded_size += len(hashes) - 1  # [] becomes a comma-separated list.
        if expanded_size > max_session_bytes:
            raise BulkTransportError("Restored JSON byte limit exceeded")
        seen.add(index)
        validated_slots.append((index, hashes))
    if used != set(table):
        raise BulkTransportError("Unreferenced image table entry")
    restored = copy.deepcopy(payload)
    restored_fields = dict(_image_fields(restored))
    for index, hashes in validated_slots:
        restored_fields[index]["images"] = [table[key] for key in hashes]
    _, digest = canonical_json_digest(restored, max_session_bytes)
    if digest != envelope["payload_sha256"]:
        raise BulkTransportError("Restored payload hash mismatch")
    return restored

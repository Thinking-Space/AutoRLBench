"""Bounded same-key retries over fresh connections; no 404/new-attempt retry."""
from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import logging
import time
from dataclasses import dataclass

import httpx

from polar.rollout.submission import SUBMIT_PATH, DIGEST_HEADER, canonical_payload

logger = logging.getLogger(__name__)
TOTAL_TIMEOUT = 180.0
READ_TIMEOUT = 60.0
PHASE_TIMEOUT = 15.0
MAX_ATTEMPTS = 3
MAX_ACK_BYTES = 16384


class SubmissionError(RuntimeError):
    """Fatal uncertainty: scheduler MUST NOT replace this task with a new ID."""


@dataclass(frozen=True)
class SubmittedTask:
    task_id: str
    body_bytes: int


def _fresh_client():
    # Private to this operation. No status/bulk pool or stale connection reuse.
    return httpx.AsyncClient(
        limits=httpx.Limits(max_connections=1, max_keepalive_connections=0),
        timeout=httpx.Timeout(READ_TIMEOUT, connect=PHASE_TIMEOUT,
                             write=PHASE_TIMEOUT, pool=PHASE_TIMEOUT),
        follow_redirects=False, trust_env=False,
    )


async def submit_task(base_url: str, payload: dict) -> SubmittedTask:
    if not isinstance(payload, dict):
        raise SubmissionError("Task payload must be a mapping")
    task_id = payload.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        raise SubmissionError("Submission requires a nonempty immutable task ID")
    try:
        raw = canonical_payload(payload)
        digest = hashlib.sha256(raw).hexdigest()
        body = gzip.compress(raw, compresslevel=9)
    except (ValueError, TypeError, OverflowError) as exc:
        raise SubmissionError("Task payload cannot be serialized canonically") from exc
    headers = {"Content-Type": "application/json", "Content-Encoding": "gzip",
               "Accept-Encoding": "identity",
               DIGEST_HEADER: digest}
    url = base_url.rstrip("/") + SUBMIT_PATH
    start = time.monotonic()
    deadline = asyncio.timeout(TOTAL_TIMEOUT)
    last_error = None
    try:
        async with deadline, _fresh_client() as client:
            for attempt in range(1, MAX_ATTEMPTS + 1):
                logger.info("Polar submission start task=%s attempt=%d body_bytes=%d digest=%s",
                            task_id, attempt, len(body), digest)
                try:
                    async with client.stream("POST", url, content=body, headers=headers) as response:
                        if response.headers.get("content-encoding", "identity").lower() not in {"", "identity"}:
                            raise SubmissionError("Compressed submission ACK is unsupported")
                        chunks = bytearray()
                        async for chunk in response.aiter_raw():
                            if len(chunks) + len(chunk) > MAX_ACK_BYTES:
                                raise SubmissionError("Submission ACK exceeds size bound")
                            chunks.extend(chunk)
                        if response.status_code in {408, 429, 500, 502, 503, 504}:
                            raise httpx.HTTPStatusError("Retryable submission status",
                                                       request=response.request, response=response)
                        if response.status_code != 200:
                            raise SubmissionError(
                                f"Submission rejected HTTP {response.status_code}; no legacy fallback/new attempt")
                        try:
                            ack = json.loads(chunks)
                        except (ValueError, UnicodeError) as exc:
                            raise SubmissionError("Malformed submission ACK") from exc
                        if not isinstance(ack, dict) or not (
                            ack.get("task_id") == task_id and ack.get("request_digest") == digest
                            and type(ack.get("submission_protocol")) is int
                            and ack.get("submission_protocol") == 1 and ack.get("durable") is True
                            and isinstance(ack.get("status"), str)
                            and ack.get("status") in {"running", "completed", "failed"}
                        ):
                            raise SubmissionError("Submission ACK identity/protocol mismatch")
                    logger.info("Polar submission accepted task=%s attempt=%d elapsed_ms=%.3f",
                                task_id, attempt, (time.monotonic()-start)*1000)
                    return SubmittedTask(task_id, len(body))
                except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                    last_error = exc
                    logger.warning("Polar submission retry SAME_ID task=%s attempt=%d error=%s elapsed_ms=%.3f",
                                   task_id, attempt, type(exc).__name__, (time.monotonic()-start)*1000)
                    if attempt < MAX_ATTEMPTS:
                        await asyncio.sleep(0.25 * attempt)
            raise SubmissionError("Submission acceptance unresolved; no new attempt allowed") from last_error
    except TimeoutError as exc:
        message = ("Submission total deadline exceeded" if deadline.expired()
                   else "Submission transport/cleanup timed out")
        raise SubmissionError(message + "; no new attempt allowed") from exc
    except SubmissionError:
        raise
    except Exception as exc:
        raise SubmissionError("Unexpected submission failure; acceptance may be unknown") from exc

"""HTTP body compression helpers for large trajectory payloads.

Large ``TaskResult`` / ``SessionResult`` callbacks between the gateway, rollout
server, and trainer routinely exceed a hundred megabytes of JSON. Compressing
those bodies with stdlib gzip typically cuts the wire size by 5-10x on the text
portion (tokens, ids, logprobs) at negligible CPU cost, and both sides here run
in the same trusted network so the trade-off is one-sided.

The helpers here are stdlib-only (no orjson / zstd dependency) so they can be
enabled without any packaging change on the rollout hosts.
"""

from __future__ import annotations

import gzip
import json
from typing import Any, Awaitable, Callable, MutableMapping

from fastapi import FastAPI
from starlette.middleware.gzip import GZipMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Bodies below this threshold don't benefit meaningfully from compression once
# HTTP framing overhead is accounted for; keep them uncompressed so that tiny
# heartbeats and dispatch acks don't pay a gzip CPU tax.
DEFAULT_MIN_COMPRESS_BYTES = 16 * 1024


def encode_json_body(
    payload: Any,
    *,
    min_compress_bytes: int = DEFAULT_MIN_COMPRESS_BYTES,
    compress_level: int = 4,
) -> tuple[bytes, dict[str, str]]:
    """Serialize ``payload`` to compact JSON and optionally gzip it.

    Returns ``(body, headers)`` suitable for passing to ``httpx``::

        body, headers = encode_json_body(payload)
        await client.post(url, content=body, headers=headers)

    Using ``content=`` (not ``json=``) lets us serialize once and set the
    ``Content-Encoding`` header when we actually gzip. ``json.dumps`` with the
    compact separator drops all optional whitespace, saving ~10-20% vs the
    default even before compression.

    Recipient contract: whenever this function may emit ``Content-Encoding:
    gzip``, the receiving FastAPI/Starlette app MUST install
    :func:`install_gzip_request_middleware` (or :func:`install_gzip_middleware`)
    or FastAPI will read the raw gzip bytes as if they were JSON and return a
    parse error. Pass ``min_compress_bytes=float("inf")`` to force uncompressed
    output when talking to a legacy endpoint.
    """
    raw = json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if len(raw) >= min_compress_bytes:
        return gzip.compress(raw, compresslevel=compress_level), {
            **headers,
            "Content-Encoding": "gzip",
        }
    return raw, headers


class GzipRequestMiddleware:
    """Pure-ASGI middleware that gunzips request bodies tagged ``Content-Encoding: gzip``.

    Starlette's built-in ``GZipMiddleware`` only compresses *responses*; there
    is no equivalent for inbound requests. This middleware inspects the
    ``Content-Encoding`` header on incoming HTTP requests, buffers and
    decompresses the body, and rewrites both the receive stream and the header
    list so downstream handlers see plain JSON bytes without any code change.

    Implemented at the raw ASGI layer (not ``BaseHTTPMiddleware``) because
    Starlette does not propagate modified receive streams through the
    ``BaseHTTPMiddleware`` wrapper reliably.

    Requests without ``Content-Encoding: gzip`` are passed through unchanged,
    preserving compatibility with legacy clients.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = scope.get("headers") or []
        encoding = b""
        for name, value in headers:
            if name.lower() == b"content-encoding":
                encoding = value.lower()
                break
        if b"gzip" not in encoding:
            await self.app(scope, receive, send)
            return

        # Buffer the full request body (rollout callbacks always deliver in a
        # single POST; there is no streaming path to preserve).
        buffer = bytearray()
        more_body = True
        while more_body:
            message = await receive()
            if message["type"] == "http.disconnect":
                # Client hung up mid-upload; propagate cleanly.
                await self.app(scope, receive, send)
                return
            if message["type"] == "http.request":
                buffer.extend(message.get("body") or b"")
                more_body = message.get("more_body", False)
            else:
                await self.app(scope, receive, send)
                return

        try:
            decompressed = gzip.decompress(bytes(buffer)) if buffer else b""
        except (OSError, gzip.BadGzipFile):
            # Malformed gzip: reject with 400 so the client sees the problem
            # rather than a confusing JSON parse error downstream.
            await send(
                {
                    "type": "http.response.start",
                    "status": 400,
                    "headers": [
                        (b"content-type", b"application/json"),
                    ],
                }
            )
            await send(
                {
                    "type": "http.response.body",
                    "body": b'{"detail":"malformed gzip body"}',
                }
            )
            return

        # Rewrite headers so downstream (uvicorn, FastAPI) sees the
        # post-decompression body length and drops the encoding tag.
        new_headers: list[tuple[bytes, bytes]] = []
        for name, value in headers:
            lower = name.lower()
            if lower == b"content-encoding":
                continue
            if lower == b"content-length":
                new_headers.append((name, str(len(decompressed)).encode()))
                continue
            new_headers.append((name, value))
        # If no content-length was set originally, add one now.
        if not any(name.lower() == b"content-length" for name, _ in new_headers):
            new_headers.append((b"content-length", str(len(decompressed)).encode()))
        scope = {**scope, "headers": new_headers}

        replayed = {"sent": False}

        async def _replay_receive() -> Message:
            if replayed["sent"]:
                return {"type": "http.request", "body": b"", "more_body": False}
            replayed["sent"] = True
            return {"type": "http.request", "body": decompressed, "more_body": False}

        await self.app(scope, _replay_receive, send)


def install_gzip_request_middleware(app: FastAPI | ASGIApp) -> None:
    """Attach :class:`GzipRequestMiddleware` to a FastAPI/Starlette app."""
    app.add_middleware(GzipRequestMiddleware)


def install_gzip_middleware(
    app: FastAPI | ASGIApp,
    *,
    minimum_size: int = DEFAULT_MIN_COMPRESS_BYTES,
    compresslevel: int = 4,
) -> None:
    """Install both request-decompression and response-compression middleware.

    Trainer/eval poll paths pull ``TaskStatus`` payloads from the rollout
    server with GET, so we also want the *response* body compressed.
    Starlette's built-in ``GZipMiddleware`` handles that transparently when the
    client sends ``Accept-Encoding: gzip`` (httpx does by default).
    """
    # add_middleware wraps in LIFO order: the last-added middleware runs first
    # on the request path. Add the response-side gzipper first so it sits
    # innermost, then the request-side gunzipper so it runs first and hands a
    # plain body down the rest of the stack.
    app.add_middleware(
        GZipMiddleware,
        minimum_size=minimum_size,
        compresslevel=compresslevel,
    )
    app.add_middleware(GzipRequestMiddleware)

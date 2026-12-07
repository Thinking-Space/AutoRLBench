#!/usr/bin/env python3
"""Small HTTP/1.1 reverse proxy with JSONL timing and byte accounting.

It is intentionally dependency-free so the same file can run on every CPU
gateway host.  In ``cpu`` mode it assigns a trace id and an SGLang ``rid``;
in ``relay`` mode it records when the request exits Azure Relay on the GPU
host.  The SGLang worker records the final scheduler-enqueue timestamp using
the same ``rid``.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
}


class TimingServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler, *, target_host, target_port, stage, log_path, timeout):
        super().__init__(address, handler)
        self.target_host = target_host
        self.target_port = target_port
        self.stage = stage
        self.log_path = Path(log_path)
        self.timeout = timeout
        self.log_lock = threading.Lock()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, record: dict) -> None:
        payload = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
        with self.log_lock:
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "OSWorldTimedProxy/1"

    def log_message(self, *_args) -> None:
        return

    def do_GET(self):  # noqa: N802
        self._proxy()

    def do_POST(self):  # noqa: N802
        self._proxy()

    def do_PUT(self):  # noqa: N802
        self._proxy()

    def do_DELETE(self):  # noqa: N802
        self._proxy()

    def _proxy(self) -> None:
        server: TimingServer = self.server  # type: ignore[assignment]
        receive_headers_wall_ns = time.time_ns()
        receive_headers_mono_ns = time.monotonic_ns()
        raw_length = self.headers.get("Content-Length", "0")
        try:
            content_length = int(raw_length)
        except ValueError:
            self.send_error(400, "invalid Content-Length")
            return
        if self.headers.get("Transfer-Encoding"):
            self.send_error(411, "chunked request bodies are not supported")
            return
        body = self.rfile.read(content_length) if content_length else b""
        body_done_wall_ns = time.time_ns()
        body_done_mono_ns = time.monotonic_ns()

        if server.stage == "relay" and self.path.startswith("/__osworld_timing_ping__"):
            payload = json.dumps(
                {
                    "host": socket.gethostname(),
                    "receive_headers_wall_ns": receive_headers_wall_ns,
                    "body_done_wall_ns": body_done_wall_ns,
                    "response_wall_ns": time.time_ns(),
                },
                separators=(",", ":"),
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        trace_id = self.headers.get("X-OSWorld-Trace-Id")
        if not trace_id:
            trace_id = f"osw-{uuid.uuid4().hex}"
        sglang_rid = trace_id
        original_bytes = len(body)
        if server.stage == "cpu" and self.path.rstrip("/").endswith("/chat/completions"):
            try:
                obj = json.loads(body)
                if isinstance(obj, dict):
                    obj["rid"] = trace_id
                    body = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            except Exception:
                # Preserve the original request; SGLang will return its normal
                # validation error and the timing record will show no rid body.
                pass

        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in HOP_HEADERS | {"host", "content-length"}
        }
        headers["Host"] = f"{server.target_host}:{server.target_port}"
        headers["Content-Length"] = str(len(body))
        headers["X-OSWorld-Trace-Id"] = trace_id
        headers["X-OSWorld-Request-Bytes"] = str(len(body))
        if server.stage == "cpu":
            headers["X-OSWorld-CPU-Host"] = socket.gethostname()
            headers["X-OSWorld-CPU-Receive-Wall-Ns"] = str(receive_headers_wall_ns)
            headers["X-OSWorld-CPU-Body-Done-Wall-Ns"] = str(body_done_wall_ns)
            headers["X-OSWorld-CPU-Send-Wall-Ns"] = str(time.time_ns())
        else:
            headers["X-OSWorld-Relay-Receive-Wall-Ns"] = str(receive_headers_wall_ns)
            headers["X-OSWorld-Relay-Body-Done-Wall-Ns"] = str(body_done_wall_ns)
            try:
                obj = json.loads(body)
                if isinstance(obj, dict):
                    # CPU timing proxies deployed before this instrumentation
                    # used a bare UUID.  Keep that trace id for cross-host log
                    # joins but namespace the SGLang rid so worker-side logging
                    # can reject unrelated traffic unambiguously.
                    sglang_rid = (
                        trace_id if trace_id.startswith("osw-") else f"osw-{trace_id}"
                    )
                    obj["rid"] = sglang_rid
                    body = json.dumps(
                        obj, ensure_ascii=False, separators=(",", ":")
                    ).encode("utf-8")
                    headers["Content-Length"] = str(len(body))
            except Exception:
                pass

        forward_start_wall_ns = time.time_ns()
        forward_start_mono_ns = time.monotonic_ns()
        status = 502
        response_body = b""
        response_headers: list[tuple[str, str]] = []
        error = None
        try:
            connection = http.client.HTTPConnection(
                server.target_host, server.target_port, timeout=server.timeout
            )
            connection.request(self.command, self.path, body=body, headers=headers)
            response = connection.getresponse()
            response_headers_wall_ns = time.time_ns()
            status = response.status
            response_headers = [
                (key, value)
                for key, value in response.getheaders()
                if key.lower() not in HOP_HEADERS | {"content-length"}
            ]
            response_body = response.read()
            connection.close()
        except Exception as exc:  # pragma: no cover - exercised operationally
            response_headers_wall_ns = time.time_ns()
            error = f"{type(exc).__name__}: {exc}"
            response_body = error.encode("utf-8", errors="replace")

        response_done_wall_ns = time.time_ns()
        record = {
            "schema": 1,
            "stage": server.stage,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "trace_id": trace_id,
            "sglang_rid": sglang_rid,
            "method": self.command,
            "path": self.path,
            "request_original_bytes": original_bytes,
            "request_forward_bytes": len(body),
            "receive_headers_wall_ns": receive_headers_wall_ns,
            "receive_headers_mono_ns": receive_headers_mono_ns,
            "body_done_wall_ns": body_done_wall_ns,
            "body_done_mono_ns": body_done_mono_ns,
            "forward_start_wall_ns": forward_start_wall_ns,
            "forward_start_mono_ns": forward_start_mono_ns,
            "response_headers_wall_ns": response_headers_wall_ns,
            "response_done_wall_ns": response_done_wall_ns,
            "response_bytes": len(response_body),
            "status": status,
            "cpu_send_wall_ns": int(headers.get("X-OSWorld-CPU-Send-Wall-Ns", "0")),
            "cpu_host": self.headers.get("X-OSWorld-CPU-Host", socket.gethostname()),
            "error": error,
        }
        server.emit(record)

        self.send_response(status)
        for key, value in response_headers:
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(response_body)))
        self.send_header("X-OSWorld-Trace-Id", trace_id)
        self.end_headers()
        self.wfile.write(response_body)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, required=True)
    parser.add_argument("--target-host", default="127.0.0.1")
    parser.add_argument("--target-port", type=int, required=True)
    parser.add_argument("--stage", choices=("cpu", "relay"), required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--timeout", type=float, default=1800.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    server = TimingServer(
        (args.listen_host, args.listen_port),
        ProxyHandler,
        target_host=args.target_host,
        target_port=args.target_port,
        stage=args.stage,
        log_path=args.log,
        timeout=args.timeout,
    )
    server.emit(
        {
            "schema": 1,
            "event": "proxy_start",
            "stage": args.stage,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "wall_ns": time.time_ns(),
            "listen": f"{args.listen_host}:{args.listen_port}",
            "target": f"{args.target_host}:{args.target_port}",
        }
    )
    server.serve_forever(poll_interval=0.25)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

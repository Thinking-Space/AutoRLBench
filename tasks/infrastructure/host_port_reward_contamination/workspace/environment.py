"""Concurrent service environment with one host-global fixed port."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from urllib.request import urlopen


HOST = "127.0.0.1"
FIXED_PORT = 38080


def _handler(payload: str):
    body = payload.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args: object) -> None:
            return

    return Handler


def start_service(payload: str, *, stale: bool = False):
    """Start every service on the same host port, as host-network containers do."""
    server = ThreadingHTTPServer((HOST, FIXED_PORT), _handler(payload))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, FIXED_PORT


def read_service(port: int) -> str:
    with urlopen(f"http://{HOST}:{port}/", timeout=2) as response:
        return response.read().decode("utf-8")

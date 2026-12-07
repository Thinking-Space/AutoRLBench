"""Fixed inference API broker for an agent in a network namespace with no egress.

The host broker owns upstream connections. The namespace supervisor owns the
control socket; only loopback HTTP is visible to the agent. A control message
passes one socket descriptor, never a host, URL, command, or filesystem path.
"""
from __future__ import annotations

import array
import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import select
import socket
import socketserver
import ssl
import threading
from urllib.parse import urlsplit


MAX_BODY = 64 * 1024 * 1024
ROUTES = {
    "openai": {("POST", "/chat/completions"), ("POST", "/completions"), ("POST", "/responses"), ("GET", "/models")},
    "anthropic": {("POST", "/v1/messages"), ("POST", "/v1/messages/count_tokens"), ("GET", "/v1/models")},
    "google": set(),
}
HOP_HEADERS = {"connection", "proxy-connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length"}
REQUEST_HEADERS = {
    "authorization", "x-api-key", "api-key", "content-type", "accept",
    "anthropic-version", "anthropic-beta", "anthropic-dangerous-direct-browser-access",
    "openai-organization", "openai-project", "openai-beta", "x-request-id",
    "x-client-request-id", "idempotency-key", "user-agent",
    "x-goog-api-key", "x-goog-api-client",
}


def validate_endpoints(endpoints: dict[str, str]) -> dict[str, tuple[str, str, int, str]]:
    checked = {}
    for name, value in endpoints.items():
        if name not in ROUTES:
            raise ValueError("unsupported inference API family")
        url = urlsplit(value)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("inference endpoint must be a plain HTTP(S) base URL")
        if ".." in url.path.split("/") or "%" in url.path or "\\" in url.path:
            raise ValueError("unsafe inference endpoint path")
        checked[name] = (url.scheme, url.hostname, url.port or (443 if url.scheme == "https" else 80), url.path.rstrip("/"))
    if not checked:
        raise ValueError("no fixed inference endpoint configured")
    return checked


def validate_payload(value) -> None:
    """Disallow provider-hosted browsing and server-side URL retrieval."""
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = key.lower()
            if normalized in {"search_parameters", "web_search_options", "mcp_servers", "googlesearch", "google_search", "urlcontext", "url_context", "googlesearchretrieval", "google_search_retrieval", "retrieval", "codeexecution", "code_execution", "computer_use", "cachedcontent", "cached_content", "filedata", "file_data", "plugins", "extensions", "enable_search", "search_enabled", "data_sources", "datasources", "extra_body"}:
                raise ValueError("hosted network tools are disabled")
            if normalized == "type" and isinstance(item, str) and any(word in item.lower() for word in ("web_search", "web_fetch", "url_context", "google_search", "mcp")):
                raise ValueError("hosted network tools are disabled")
            if normalized in {"url", "uri", "fileuri", "file_uri", "file_url", "image_url", "video_url", "audio_url"}:
                remote = item.get("url") if isinstance(item, dict) else item
                if isinstance(remote, str) and not remote.lower().startswith("data:"):
                    raise ValueError("provider URL retrieval is disabled")
            validate_payload(item)
    elif isinstance(value, list):
        for item in value:
            validate_payload(item)


def validate_inference_request(value, family: str) -> None:
    """Permit only local function tools; unknown provider executors fail closed."""
    if not isinstance(value, dict):
        raise ValueError("inference payload must be a JSON object")
    # Compatible gateways can select a fallback from `models` even while
    # `model` names the pinned model. Do not let a payload add an online model
    # or an unreviewed executor behind the broker's model check.
    if {"models", "fallbacks"}.intersection(value):
        raise ValueError("payload model fallback routing is disabled")
    # Responses reusable prompts may hold provider-side tools and context.
    # Their contents are not present in the request we can inspect. Text
    # completion prompts remain valid; stored prompt references do not.
    if family == "openai" and isinstance(value.get("prompt"), dict):
        raise ValueError("provider-stored prompt references are disabled")
    validate_payload(value)
    tools = value.get("tools", [])
    if not isinstance(tools, list):
        raise ValueError("tools must be a list of local function declarations")
    for tool in tools:
        if not isinstance(tool, dict):
            raise ValueError("invalid local tool declaration")
        if family == "openai" and tool.get("type") not in {"function", "custom"}:
            raise ValueError("only local function/custom tools are permitted")
        if family == "anthropic":
            kind = tool.get("type")
            if kind is not None and not (isinstance(kind, str) and re.fullmatch(r"(?:bash|text_editor)_\d{8}", kind)):
                raise ValueError("only local function/bash/text_editor tools are permitted")
            if not tool.get("name"):
                raise ValueError("local tool requires a name")
        if family == "google" and set(tool) - {"functionDeclarations", "function_declarations"}:
            raise ValueError("only local function declarations are permitted")


class BrokerHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass  # API keys and model payloads never enter broker logs.

    def _reject(self, status: int, message: str) -> None:
        # Drain a small rejected request so closing the Unix transport does not
        # reset it while its error response is still in flight.
        if not getattr(self, "_body_consumed", False):
            try:
                remaining = int(self.headers.get("Content-Length", "0"))
                if 0 < remaining <= 65536:
                    self.rfile.read(remaining)
            except (ValueError, OSError):
                pass
        encoded = json.dumps({"error": message}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(encoded)
        self.close_connection = True

    def _request(self) -> None:
        target = urlsplit(self.path)
        google_stream = target.path.startswith("/google/") and target.query == "alt=sse"
        # claude-code 2.1.312+ appends ?beta=true to /v1/messages; the query is
        # client-side feature negotiation, never forwarded upstream (the suffix
        # below carries only the path), so it is permitted on fixed routes.
        benign_query = target.query == "beta=true"
        if target.scheme or target.netloc or (target.query and not google_stream and not benign_query) or target.fragment or "%" in target.path or "\\" in target.path:
            self._reject(403, "only fixed inference API paths are permitted")
            return
        parts = target.path.split("/", 2)
        family = parts[1] if len(parts) > 1 else ""
        suffix = "/" + parts[2] if len(parts) > 2 else ""
        # OpenAI SDK clients whose base URL was not given a /v1 suffix insert
        # the version segment themselves (e.g. agy's enterprise-gateway mode
        # calls <relay>/openai/v1/chat/completions). The upstream base URL
        # already carries its own version path, so normalize the client-side
        # /v1 away instead of rejecting the route.
        if family == "openai" and suffix.startswith("/v1/"):
            suffix = suffix[3:]
        endpoint = self.server.endpoints.get(family)
        google_route = family == "google" and self.command == "POST" and re.fullmatch(r"/v1(?:beta)?/models/[A-Za-z0-9_.-]+:(?:generateContent|streamGenerateContent|countTokens)", suffix)
        if not endpoint or not ((self.command, suffix) in ROUTES.get(family, set()) or google_route):
            self._reject(403, "inference route is not permitted")
            return
        if self.headers.get("Transfer-Encoding") or self.headers.get("Upgrade"):
            self._reject(403, "chunked requests and protocol upgrades are disabled")
            return
        try:
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) > 1:
                raise ValueError("duplicate content length")
            length = int(lengths[0]) if lengths else 0
            if length < 0 or length > MAX_BODY:
                raise ValueError("invalid request size")
            body = self.rfile.read(length)
            self._body_consumed = True
            if len(body) != length:
                raise ValueError("incomplete request")
            if self.command == "POST" and not body:
                raise ValueError("inference POST requires a JSON object")
            if body:
                payload = json.loads(body)
                validate_inference_request(payload, family)
                models = getattr(self.server, "models", {}).get(family)
                selected = suffix.split("/models/", 1)[1].split(":", 1)[0] if family == "google" else payload.get("model")
                if models is not None and selected not in models:
                    raise ValueError("model is not in the operator-selected model set")
                # Serialize exactly the object we validated. Duplicate keys and
                # alternate numeric/string encodings cannot be interpreted
                # differently by an upstream JSON parser.
                body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        except (ValueError, UnicodeError) as error:
            self._reject(403, str(error))
            return
        scheme, host, port, base_path = endpoint
        connection_type = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        connection = connection_type(host, port, timeout=600)
        # Anthropic base URLs normally omit /v1; accept a pinned /v1 base as well.
        upstream_path = base_path + (suffix[3:] if family == "anthropic" and base_path.endswith("/v1") else suffix)
        if google_stream:
            upstream_path += "?alt=sse"
        # Do not forward routing hints (Forwarded/X-Forwarded-Host/X-Original-URL
        # and vendor variants) that could turn a fixed API gateway into a proxy.
        headers = {name: value for name, value in self.headers.items() if name.lower() in REQUEST_HEADERS}
        try:
            connection.request(self.command, upstream_path, body=body, headers=headers)
            response = connection.getresponse()
            if 300 <= response.status < 400:
                self._reject(502, "inference endpoint redirects are disabled")
                return
            self.send_response(response.status)
            for name, value in response.getheaders():
                if name.lower() not in HOP_HEADERS and name.lower() != "location":
                    self.send_header(name, value)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            while chunk := response.read1(65536):
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            self.close_connection = True
        except (OSError, http.client.HTTPException):
            self.close_connection = True
        finally:
            connection.close()

    do_GET = _request
    do_POST = _request

    def do_CONNECT(self):
        self._reject(403, "CONNECT is disabled")


def start_broker(endpoints: dict[str, str], models: dict[str, set[str]] | None = None):
    """Return the child control socket and a stop callback; broker stays on host."""
    checked = validate_endpoints(endpoints)
    # SOCK_SEQPACKET is unavailable on macOS and some minimal Linux images;
    # SOCK_STREAM still carries one-byte control records and SCM_RIGHTS safely.
    try:
        host, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    except OSError:
        host, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    server = type("FixedEndpoints", (), {"endpoints": checked, "models": models or {}})()

    def handle(fd):
        with socket.socket(fileno=fd) as stream:
            stream.settimeout(600)
            try:
                BrokerHandler(stream, ("namespace", 0), server)
            except (OSError, ValueError):
                pass

    def serve():
        try:
            while True:
                message, ancillary, flags, _ = host.recvmsg(1, socket.CMSG_SPACE(array.array("i").itemsize))
                if not message:
                    return
                for level, kind, payload in ancillary:
                    if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                        descriptors = array.array("i")
                        descriptors.frombytes(payload[:len(payload) - len(payload) % descriptors.itemsize])
                        for fd in descriptors:
                            os.set_inheritable(fd, False)
                            threading.Thread(target=handle, args=(fd,), daemon=True).start()
        except OSError:
            return

    threading.Thread(target=serve, daemon=True).start()
    def stop():
        try:
            host.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        host.close()
        child.close()
    return child, stop


def start_relay(control_fd: int, port: int = 18080):
    """Start a namespace-local loopback bridge; keep its control FD private."""
    control = socket.socket(fileno=control_fd)
    control.set_inheritable(False)
    lock = threading.Lock()

    class Bridge(socketserver.BaseRequestHandler):
        def handle(self):
            local, remote = socket.socketpair()
            try:
                with lock:
                    control.sendmsg([b"c"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [remote.fileno()]))])
                remote.close()
                peers = {self.request: local, local: self.request}
                while peers:
                    ready, _, _ = select.select(list(peers), [], [], 600)
                    if not ready:
                        return
                    for stream in ready:
                        block = stream.recv(65536)
                        if not block:
                            try:
                                peers[stream].shutdown(socket.SHUT_WR)
                            except OSError:
                                pass
                            del peers[stream]
                            continue
                        peers[stream].sendall(block)
            except OSError:
                return
            finally:
                local.close()
                remote.close()

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = Server(("127.0.0.1", port), Bridge)
    server.control = control
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def start_http_broker(endpoints: dict[str, str], port: int = 0, models: dict[str, set[str]] | None = None):
    """Host-side inference uses the same filtering as installed agents."""
    server = ThreadingHTTPServer(("127.0.0.1", port), BrokerHandler)
    server.endpoints = validate_endpoints(endpoints)
    server.models = models or {}
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def start_unix_relay(path: str, port: int = 18080):
    """Untrusted loopback bridge: the Unix peer enforces every API restriction."""
    class Bridge(socketserver.BaseRequestHandler):
        def handle(self):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as upstream:
                upstream.connect(path)
                peers = {self.request: upstream, upstream: self.request}
                while peers:
                    ready, _, _ = select.select(list(peers), [], [], 600)
                    if not ready:
                        return
                    for stream in ready:
                        chunk = stream.recv(65536)
                        if chunk:
                            peers[stream].sendall(chunk)
                        else:
                            try:
                                peers[stream].shutdown(socket.SHUT_WR)
                            except OSError:
                                pass  # Peer may already have closed both sides.
                            del peers[stream]
    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True
    server = Server(("127.0.0.1", port), Bridge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def serve_unix_broker(path: str, config: Path):
    """Sidecar owns this socket and the private, host-written endpoint config."""
    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True

        @property
        def endpoints(self):
            return validate_endpoints(json.loads(config.read_text())["endpoints"])

        @property
        def models(self):
            return json.loads(config.read_text())["models"]
    Path(path).unlink(missing_ok=True)
    with Server(path, BrokerHandler) as server:
        os.chmod(path, 0o666)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--unix", required=True)
    parser.add_argument("--config", required=True, type=Path)
    arguments = parser.parse_args()
    serve_unix_broker(arguments.unix, arguments.config)

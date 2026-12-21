from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from autorlbench.runtimes import api_relay
from autorlbench.runtimes.api_relay import start_broker, start_relay, start_http_broker, start_unix_relay, validate_endpoints, validate_payload, validate_inference_request


class RelayTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        requests = self.requests

        class Upstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                requests.append((self.path, self.headers.get("Host"), body, dict(self.headers)))
                if json.loads(body).get("redirect"):
                    self.send_response(302)
                    self.send_header("Location", "http://example.org/answer")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for chunk in (b'data: {"text":"hello"}\n\n', b'data: [DONE]\n\n'):
                    self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        self.upstream.daemon_threads = True
        threading.Thread(target=self.upstream.serve_forever, daemon=True).start()
        port = self.upstream.server_address[1]
        self.control, self.stop = start_broker({"openai": f"http://127.0.0.1:{port}/v1", "anthropic": f"http://127.0.0.1:{port}"})
        self.relay = start_relay(self.control.detach(), port=0)
        self.addCleanup(self.upstream.server_close)
        self.addCleanup(self.upstream.shutdown)
        self.addCleanup(self.stop)
        self.addCleanup(self.relay.server_close)
        self.addCleanup(self.relay.shutdown)
        self.addCleanup(self.relay.control.close)

    def request(self, path, body=None, method="POST", headers=None):
        connection = http.client.HTTPConnection(*self.relay.server_address, timeout=3)
        try:
            connection.request(method, path, json.dumps(body or {}), {"Content-Type": "application/json", **(headers or {})})
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def test_fixed_upstream_preserves_api_path_and_streams_concurrently(self):
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda _: self.request("/openai/chat/completions", {"stream": True}), range(3)))
        self.assertTrue(all(status == 200 and b"[DONE]" in body for status, body in results))
        self.assertEqual([x[0] for x in self.requests], ["/v1/chat/completions"] * 3)
        status, _ = self.request("/anthropic/v1/messages")
        self.assertEqual(status, 200)
        self.assertEqual(self.requests[-1][0], "/v1/messages")

    def test_agent_cannot_change_host_or_route(self):
        for path, method, headers in (
            ("https://raw.githubusercontent.com/a/b/main/x", "POST", {}),
            ("/openai/../../secret", "POST", {}),
            ("/openai/%2e%2e/secret", "POST", {}),
            ("raw.githubusercontent.com:443", "CONNECT", {}),
            ("/openai/chat/completions", "POST", {"Upgrade": "websocket"}),
        ):
            with self.subTest(path=path):
                status, _ = self.request(path, method=method, headers=headers)
                self.assertEqual(status, 403)
        self.assertEqual(self.requests, [])
        status, _ = self.request("/openai/chat/completions", headers={
            "Host": "raw.githubusercontent.com", "X-Forwarded-Host": "raw.githubusercontent.com",
            "X-Original-URL": "/oracle", "Authorization": "Bearer fixture",
        })
        self.assertEqual(status, 200)
        self.assertNotIn("raw.githubusercontent.com", self.requests[-1][1])
        self.assertNotIn("X-Forwarded-Host", self.requests[-1][3])
        self.assertNotIn("X-Original-URL", self.requests[-1][3])
        self.assertEqual(self.requests[-1][3]["Authorization"], "Bearer fixture")

    def test_redirects_and_hosted_fetch_tools_are_rejected(self):
        status, _ = self.request("/openai/chat/completions", {"redirect": True})
        self.assertEqual(status, 502)
        for body in (
            {"tools": [{"type": "web_search_preview"}]},
            {"tools": [{"type": "web_fetch_20250910"}]},
            {"messages": [{"content": [{"image_url": {"url": "https://github.com/foo"}}]}]},
            {"search_parameters": {"mode": "auto"}},
            {"contents": [{"parts": [{"fileData": {"fileUri": "https://github.com/oracle"}}]}]},
            {"cachedContent": "cachedContents/private-oracle"},
            {"plugins": [{"id": "web"}]},
            {"enable_search": True},
            {"data_sources": [{"type": "azure_search"}]},
            {"extra_body": {"tools": [{"type": "code_interpreter"}]}},
            {"model": "pinned", "models": ["other-provider/online"]},
            {"model": "pinned", "fallbacks": [{"model": "other-provider/online"}]},
            {"model": "pinned", "prompt": {"id": "pmpt_with_hosted_tools", "version": "1"}},
        ):
            status, _ = self.request("/openai/chat/completions", body)
            self.assertEqual(status, 403)
        self.assertEqual(len(self.requests), 1)

    def test_upstream_receives_only_canonical_validated_json(self):
        connection = http.client.HTTPConnection(*self.relay.server_address, timeout=3)
        try:
            connection.request("POST", "/openai/chat/completions", '{"tools":[{"type":"web_search"}],"tools":[]}')
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            response.read()
        finally:
            connection.close()
        self.assertEqual(self.requests[-1][2], b'{"tools":[]}')

    def test_endpoint_validation_and_inline_images(self):
        for endpoint in ("https://u:p@api.example.com/v1", "https://api.example.com/v1?target=x", "file:///tmp/socket"):
            with self.assertRaises(ValueError):
                validate_endpoints({"openai": endpoint})
        validate_payload({"image_url": "data:image/png;base64,aaaa"})
        validate_payload({"tools": [{"type": "function", "function": {"name": "web_search"}}]})

    def test_unknown_hosted_tool_executors_fail_closed(self):
        for family, body in (
            ("openai", {"tools": [{"type": "code_interpreter"}]}),
            ("openai", {"tools": [{"type": "file_search"}]}),
            ("openai", {"tools": [{"type": "future_provider_executor"}]}),
            ("anthropic", {"tools": [{"type": "computer_20250124", "name": "computer"}]}),
            ("google", {"tools": [{"googleSearch": {}}]}),
            ("google", {"tools": [{"futureExecutor": {}}]}),
        ):
            with self.subTest(family=family, body=body), self.assertRaises(ValueError):
                validate_inference_request(body, family)
        for family, body in (
            ("openai", {"tools": [{"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}}]}),
            ("anthropic", {"tools": [{"name": "bash", "input_schema": {"type": "object"}}]}),
            ("anthropic", {"tools": [{"type": "bash_20250124", "name": "bash"}]}),
            ("google", {"tools": [{"functionDeclarations": [{"name": "shell"}]}]}),
        ):
            validate_inference_request(body, family)

    def test_empty_post_cannot_bypass_payload_and_model_checks(self):
        connection = http.client.HTTPConnection(*self.relay.server_address, timeout=3)
        try:
            connection.request("POST", "/openai/chat/completions", b"")
            response = connection.getresponse()
            self.assertEqual(response.status, 403)
            response.read()
        finally:
            connection.close()
        self.assertEqual(self.requests, [])

    def test_host_side_inference_is_filtered_and_model_pinned(self):
        broker = start_http_broker({"openai": f"http://127.0.0.1:{self.upstream.server_address[1]}/v1"}, models={"openai": {"test-model"}})
        self.addCleanup(broker.server_close)
        self.addCleanup(broker.shutdown)
        for body, expected in (({"model": "test-model"}, 200), ({"model": "other-model"}, 403), ({"model": "test-model", "tools": [{"type": "web_search"}]}, 403)):
            connection = http.client.HTTPConnection(*broker.server_address, timeout=3)
            try:
                connection.request("POST", "/openai/chat/completions", json.dumps(body))
                response = connection.getresponse()
                self.assertEqual(response.status, expected)
                response.read()
            finally:
                connection.close()
        self.assertEqual(len(self.requests), 1)

    def test_google_genai_route_is_pinned_and_streams(self):
        broker = start_http_broker(
            {"google": f"http://127.0.0.1:{self.upstream.server_address[1]}"},
            models={"google": {"gemini-4-neon-a-ruiyu"}},
        )
        self.addCleanup(broker.server_close)
        self.addCleanup(broker.shutdown)
        body = {
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "tools": [{"functionDeclarations": [{"name": "read_file"}]}],
            "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}},
        }
        cases = (
            ("/google/v1beta/models/gemini-4-neon-a-ruiyu:streamGenerateContent?alt=sse", body, 200),
            ("/google/v1beta/models/gemini-4-neon-a-ruiyu:streamGenerateContent?alt=sse", {**body, "tools": [{"googleSearch": {}}]}, 403),
            ("/google/v1beta/models/other-model:streamGenerateContent?alt=sse", body, 403),
        )
        for path, payload, expected in cases:
            connection = http.client.HTTPConnection(*broker.server_address, timeout=3)
            try:
                connection.request("POST", path, json.dumps(payload), {"Content-Type": "application/json", "Authorization": "Bearer fixture"})
                response = connection.getresponse()
                status, result = response.status, response.read()
            finally:
                connection.close()
            self.assertEqual(status, expected)
            if expected == 200:
                self.assertIn(b"[DONE]", result)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.requests[0][0], "/v1beta/models/gemini-4-neon-a-ruiyu:streamGenerateContent?alt=sse")
        self.assertEqual(self.requests[0][3]["Authorization"], "Bearer fixture")

    def test_native_unix_sidecar_transport_enforces_same_request_rules(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            socket_path = str(path / "broker.sock")
            config = path / "endpoints.json"
            config.write_text(json.dumps({"endpoints": {"openai": f"http://127.0.0.1:{self.upstream.server_address[1]}/v1"}, "models": {"openai": ["pinned"]}}))
            process = subprocess.Popen([sys.executable, "-I", api_relay.__file__, "--unix", socket_path, "--config", str(config)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                deadline = time.monotonic() + 5
                while not Path(socket_path).exists() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue(Path(socket_path).exists())
                relay = start_unix_relay(socket_path, port=0)
                try:
                    for body, expected in (({"model": "pinned", "stream": True}, 200), ({"model": "pinned", "tools": [{"type": "file_search"}]}, 403), ({"model": "other"}, 403)):
                        connection = http.client.HTTPConnection(*relay.server_address, timeout=3)
                        connection.request("POST", "/openai/chat/completions", json.dumps(body))
                        response = connection.getresponse()
                        self.assertEqual(response.status, expected)
                        result = response.read()
                        if expected == 200:
                            self.assertIn(b"[DONE]", result)
                        connection.close()
                finally:
                    relay.shutdown()
                    relay.server_close()
            finally:
                process.terminate()
                process.communicate(timeout=5)
        self.assertEqual(len(self.requests), 1)


if __name__ == "__main__":
    unittest.main()

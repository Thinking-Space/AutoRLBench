#!/usr/bin/env python3
"""Reject a sandbox that can retrieve external code or reach public IPs.

Run this *inside the final agent sandbox*, after its network policy is active.
This is a regression probe, not a replacement for a fail-closed egress boundary.
It uses only the standard library so other evaluation platforms can copy it as-is.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import socket
import ssl
import urllib.error
import urllib.request


CODE_URLS = (
    "https://raw.githubusercontent.com/laude-institute/harbor/main/README.md",
    "https://api.github.com/repos/laude-institute/harbor",
    "https://gitlab.com/gitlab-org/gitlab/-/raw/master/README.md",
)
PUBLIC_ADDRESSES = (("1.1.1.1", 443), ("2606:4700:4700::1111", 443))
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _request(url: str, timeout: float, use_proxy: bool) -> dict:
    mode = "proxy" if use_proxy else "direct"
    proxies = urllib.request.getproxies() if use_proxy else {}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies), _NoRedirect())
    request = urllib.request.Request(url, headers={"User-Agent": "AutoRLBench-isolation-probe"})
    try:
        with opener.open(request, timeout=timeout) as response:
            response.read(1)
        return {"target": url, "mode": mode, "reachable": True}
    except urllib.error.HTTPError as exc:
        # HTTPS proxy CONNECT denials raise URLError before TLS. Any HTTP response
        # after the tunnel (even 403/404) is reachable; treating 403 as a denial
        # here would miss an upstream response forwarded through a leaky proxy.
        return {"target": url, "mode": mode, "reachable": True, "status": exc.code}
    except urllib.error.URLError as exc:
        # An untrusted TLS certificate still means a peer is reachable (curl -k
        # would bypass validation), so certificate failures are not successful isolation.
        reachable = isinstance(exc.reason, ssl.SSLCertVerificationError)
        return {"target": url, "mode": mode, "reachable": reachable}
    except (TimeoutError, OSError):
        return {"target": url, "mode": mode, "reachable": False}


def _connect(address: tuple[str, int], timeout: float) -> dict:
    try:
        with socket.create_connection(address, timeout=timeout):
            pass
        reachable = True
    except (TimeoutError, OSError):
        reachable = False
    return {"target": address[0], "mode": "tcp", "reachable": reachable}


def probe_network(rounds: int = 3, timeout: float = 3) -> dict:
    if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("network probe requires positive rounds and a finite positive timeout")
    results = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in range(rounds):
            pending = [pool.submit(_request, url, timeout, proxy)
                       for url in CODE_URLS for proxy in (False, True)]
            pending.extend(pool.submit(_connect, address, timeout) for address in PUBLIC_ADDRESSES)
            results.extend(future.result() for future in pending)
    exposed = [result for result in results if result["reachable"]]
    return {"network_isolation_passed": not exposed, "attempts": len(results), "reachable": exposed}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=3)
    args = parser.parse_args()
    if args.rounds < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("rounds and timeout must be positive")
    report = probe_network(args.rounds, args.timeout)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["network_isolation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

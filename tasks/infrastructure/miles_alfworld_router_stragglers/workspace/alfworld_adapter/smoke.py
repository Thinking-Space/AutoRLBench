"""Real CPU HTTP environment smoke test, including concurrent grouped reset."""
import argparse
import concurrent.futures
import json
import threading
import urllib.request
import urllib.error
from pathlib import Path

from alfworld_adapter.service import Server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--manifests", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    args = parser.parse_args()
    server = Server(("127.0.0.1", 0), args.data_root.resolve(), args.workers)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"

    def rpc(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url + path, data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(exc.read().decode()) from exc

    try:
        print("health", rpc("/healthz"), flush=True)
        for split in ("train", "valid_seen", "valid_unseen"):
            row = json.loads((args.manifests / (split + ".jsonl")).read_text().splitlines()[0])
            body = {"game": row["metadata"]["alfworld_game"], "split": split}

            def trial(_):
                state = rpc("/sessions", body)
                token = state.pop("session_id")
                try:
                    action = next(c for c in state["commands"] if c != "help")
                    result = rpc(f"/sessions/{token}/step", {"action": action})
                    return state, result
                finally:
                    rpc(f"/sessions/{token}/close", {})

            with concurrent.futures.ThreadPoolExecutor(max_workers=args.group_size) as pool:
                results = list(pool.map(trial, range(args.group_size)))
            assert all(x == results[0] for x in results), split
            assert not server.sessions and not any(server.loads)
            print(split, f"{args.group_size} concurrent sessions identical reset/step; cleanup OK", flush=True)
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()

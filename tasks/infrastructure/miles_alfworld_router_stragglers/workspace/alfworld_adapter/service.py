"""Isolated CPU TextWorld service with process-sharded environment sessions."""
import argparse
import signal
import hashlib
import tempfile
import time
import traceback
import json
import multiprocessing
import os
import threading
import uuid
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from alfworld_adapter.data import SPLITS, game_files


def _stage_downward_library(directory):
    """Copy once from the shared filesystem, never once per episode."""
    from fast_downward import interface
    source = Path(interface.DOWNWARD_LIB_PATH)
    target = Path(directory) / "libdownward.so"
    for attempt in range(5):
        try:
            digest = hashlib.sha256()
            size = 0
            with source.open("rb") as src, target.open("wb") as dst:
                while chunk := src.read(1024 * 1024):
                    dst.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
                dst.flush()
                os.fsync(dst.fileno())
            if size != source.stat().st_size or not size:
                raise OSError("Incomplete Fast Downward library copy")
            with target.open("rb") as cached:
                actual = hashlib.sha256(cached.read()).hexdigest()
            if actual != digest.hexdigest():
                raise OSError("Fast Downward cache checksum mismatch")
            print(f"Fast Downward local library {target} bytes={size} sha256={actual}", flush=True)
            return str(target)
        except OSError:
            target.unlink(missing_ok=True)
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def _init_downward_worker(library, parent_pid):
    # ProcessPoolExecutor can spawn from a short-lived HTTP request thread.
    # Watch the parent process, not the spawning thread (PDEATHSIG would
    # also fire on that thread's exit).
    def watch_parent():
        while os.getppid() == parent_pid:
            time.sleep(1)
        os._exit(0)

    if os.getppid() != parent_pid:
        raise RuntimeError("ALFWorld service exited during worker startup")
    threading.Thread(target=watch_parent, daemon=True).start()
    # Retain Fast Downward's per-session library isolation.
    from fast_downward import interface
    if not Path(library).is_file():
        raise FileNotFoundError(library)
    interface.DOWNWARD_LIB_PATH = library


class Session:
    def __init__(self, game):
        import textworld
        import textworld.gym
        from alfworld_adapter.upstream_tw import AlfredDemangler, AlfredInfos

        infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])
        env_id = textworld.gym.register_games(
            [str(game)], infos, batch_size=1, asynchronous=False,
            max_episode_steps=50, wrappers=[AlfredDemangler(shuffle=False), AlfredInfos])
        self.env = textworld.gym.make(env_id)
        self.env.seed(0)
        self.turn = 0
        self.done = False

    @staticmethod
    def state(obs, infos, done=False):
        return {"observation": obs[0], "commands": infos["admissible_commands"][0],
                "done": bool(done), "success": bool(infos.get("won", [False])[0])}

    def reset(self):
        obs, infos = self.env.reset()
        return self.state(obs, infos)

    def step(self, action):
        if self.done:
            raise ValueError("Episode already terminated")
        obs, _, dones, infos = self.env.step([action])
        self.turn += 1
        self.done = bool(dones[0]) or self.turn >= 50
        return self.state(obs, infos, self.done)

    def close(self):
        self.env.close()


# TextWorld's PDDL parser is not thread-safe. Each process owns independent
# sessions and executes its requests serially. Different processes run in parallel.
_worker_sessions = {}


def _create(token, game):
    session = Session(game)
    try:
        state = session.reset()
    except Exception:
        session.close()
        raise
    _worker_sessions[token] = session
    return state


def _step(token, action):
    return _worker_sessions[token].step(action)


def _close(token):
    session = _worker_sessions.pop(token, None)
    if session is not None:
        session.close()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256

    def __init__(self, address, root, workers=8, manifest_dir=None):
        if workers < 1:
            raise ValueError("workers must be positive")
        self.root = root
        if manifest_dir is None:
            self.games = {split: set(game_files(root, split)) for split in SPLITS}
        else:
            # Manifests were validated when generated; avoid thousands of
            # redundant PDDL/JSON reads at every service startup.
            self.games = {}
            for split in SPLITS:
                rows = [json.loads(line)["metadata"] for line in
                        (manifest_dir / f"{split}.jsonl").read_text().splitlines() if line.strip()]
                games = {row["alfworld_game"] for row in rows
                         if row["alfworld_split"] == split}
                if len(games) != len(rows) or not games:
                    raise ValueError(f"Invalid game manifest for {split}")
                for game in games:
                    path = Path(game)
                    if path.is_absolute() or ".." in path.parts or path.parts[:2] != ("json_2.1.1", split):
                        raise ValueError(f"Invalid manifest game path: {game}")
                self.games[split] = games
        self.sessions = {}
        self.lock = threading.Lock()
        # Keep BLAS thread count bounded for CPU worker processes.
        for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            os.environ[key] = "1"
        context = multiprocessing.get_context("spawn")
        self._downward_cache = tempfile.TemporaryDirectory(prefix="alfworld-downward-", dir="/tmp")
        self.downward_library = _stage_downward_library(self._downward_cache.name)
        self._context = context
        self._parent_pid = os.getpid()
        self._closing = False
        self._recycle_after_sessions = 32
        self.workers = [self._new_pool() for _ in range(workers)]
        self.loads = [0] * workers
        self.completed = [0] * workers
        super().__init__(address, Handler)

    def _new_pool(self):
        return ProcessPoolExecutor(
            max_workers=1, mp_context=self._context,
            initializer=_init_downward_worker,
            initargs=(self.downward_library, self._parent_pid),
        )

    def _release_slot(self, worker):
        old = None
        with self.lock:
            self.loads[worker] -= 1
            self.completed[worker] += 1
            # A fresh process releases native-library mappings and TextWorld
            # registries. Never recycle a pool with a live episode.
            if (not self._closing and self.loads[worker] == 0
                    and self.completed[worker] >= self._recycle_after_sessions):
                old = self.workers[worker]
                self.workers[worker] = self._new_pool()
                self.completed[worker] = 0
        if old is not None:
            old.shutdown(wait=True, cancel_futures=True)
            print(f"ALFWorld recycled idle worker {worker}", flush=True)

    def create(self, game, split):
        if game not in self.games[split]:
            raise ValueError("Game is not in requested split")
        token = uuid.uuid4().hex
        with self.lock:
            if self._closing:
                raise RuntimeError("ALFWorld service is closing")
            worker = min(range(len(self.workers)), key=self.loads.__getitem__)
            self.loads[worker] += 1
        try:
            state = self.workers[worker].submit(_create, token, self.root / game).result()
        except Exception:
            self._release_slot(worker)
            raise
        with self.lock:
            self.sessions[token] = worker
        return {**state, "session_id": token}

    def step(self, token, action):
        with self.lock:
            worker = self.sessions[token]
            future = self.workers[worker].submit(_step, token, action)
        return future.result()

    def close(self, token):
        with self.lock:
            worker = self.sessions.pop(token, None)
            if worker is None:
                return
            pool = self.workers[worker]
        try:
            pool.submit(_close, token).result()
        finally:
            self._release_slot(worker)

    def server_close(self):
        with self.lock:
            self._closing = True
        super().server_close()
        try:
            for token in list(self.sessions):
                try:
                    self.close(token)
                except Exception:
                    traceback.print_exc()
        finally:
            for pool in self.workers:
                pool.shutdown(wait=True, cancel_futures=True)
            self._downward_cache.cleanup()


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data):
        payload = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path != "/healthz":
            return self.reply(404, {"error": "unknown route"})
        return self.reply(200, {"splits": {k: len(v) for k, v in self.server.games.items()},
                                "workers": len(self.server.workers), "downward_library_local": Path(self.server.downward_library).is_file()})

    def do_POST(self):
        created = None
        data = {}
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/sessions":
                created = self.server.create(data["game"], data["split"])
                return self.reply(200, created)
            _, _, token, operation = self.path.split("/")
            if operation == "close":
                self.server.close(token)
                return self.reply(200, {})
            if operation == "step":
                return self.reply(200, self.server.step(token, data["action"]))
            return self.reply(404, {"error": "unknown route"})
        except (BrokenPipeError, ConnectionResetError):
            if created is not None:
                self.server.close(created["session_id"])
            return
        except Exception as exc:
            print(f"ALFWorld request error: path={self.path} game={data.get('game')} split={data.get('split')}: {exc!r}", flush=True)
            traceback.print_exc()
            try:
                return self.reply(500, {"error": str(exc)})
            except (BrokenPipeError, ConnectionResetError):
                return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8190)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--manifest-dir", type=Path, default=None)
    args = parser.parse_args()
    server = Server((args.host, args.port), args.data_root.resolve(), args.workers, args.manifest_dir)
    print("ALFWorld splits:", {k: len(v) for k, v in server.games.items()}, flush=True)
    def terminate(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

"""A small HTTP service that keeps predictions up to date while the graph's nodes change.

Requests that arrive during an update wait, and are then answered by the next one together. There is no timer:
with little traffic an update holds one change, with a lot it holds many.

    POST /update   {"nodes": [3], "x": [[0.1, ...]]}   -> the predictions that changed
    GET  /predict?nodes=3,4                            -> the current predictions
    GET  /health
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

import torch
from torch import Tensor

from .gcn import LiveGCN, Way


@dataclass(frozen=True)
class Done:
    """The answer to one change. ``moved`` covers all the changes that were made together."""

    version: int
    together: int
    moved: dict[int, tuple[int, int]]


class Busy(Exception):
    """Too many changes are waiting."""


class Updates:
    """One thread changes the network. Readers never wait for it and never see half an update."""

    def __init__(self, live: LiveGCN, way: Way = "auto", room: int = 10_000):
        self._live, self._way, self._room = live, way, room
        self._waiting: list[tuple[Tensor, Tensor, Future[Done]]] = []
        self._ready = threading.Condition()
        self._closed = False
        self.version = 0
        self.labels = live.output.argmax(1)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def change(self, nodes: Tensor, x: Tensor) -> Future[Done]:
        width = self._live.inputs[0].shape[1]
        if nodes.ndim != 1 or x.shape != (len(nodes), width) or not len(nodes):
            raise ValueError(f"needs a list of nodes and {width} numbers for each")
        if int(nodes.min()) < 0 or int(nodes.max()) >= self._live.graph.nodes:
            raise ValueError(f"nodes are numbered 0 to {self._live.graph.nodes - 1}")
        if len(torch.unique(nodes)) != len(nodes):
            raise ValueError("a node appears twice")
        if not torch.isfinite(x).all():
            raise ValueError("every number must be finite")  # one NaN would stay in the network for good
        done: Future[Done] = Future()
        with self._ready:
            if self._closed or len(self._waiting) >= self._room:
                raise Busy
            self._waiting.append((nodes, x, done))
            self._ready.notify()
        return done

    def close(self) -> None:
        """Finish what is waiting, then stop."""
        with self._ready:
            self._closed = True
            self._ready.notify()
        self._thread.join()

    def _run(self) -> None:
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._waiting or self._closed)
                batch, self._waiting = self._waiting, []
            if not batch:
                return
            try:
                done = self._apply(batch)
            except Exception as problem:
                for *_, answer in batch:
                    answer.set_exception(problem)
                continue
            for *_, answer in batch:
                answer.set_result(done)

    def _apply(self, batch: list[tuple[Tensor, Tensor, Future[Done]]]) -> Done:
        # if a node changed twice, the later values count
        last = {
            node: (i, j) for i, (nodes, _, _) in enumerate(batch) for j, node in enumerate(nodes.tolist())
        }
        x = torch.stack([batch[i][1][j] for i, j in last.values()])
        touched = self._live.update(torch.tensor(list(last)), x, self._way)
        before, after = self.labels[touched], self._live.output[touched].argmax(1)
        other = before != after
        labels = self.labels.clone()
        labels[touched] = after
        self.labels, self.version = labels, self.version + 1  # readers hold either the old or the new list
        moved = zip(touched[other].tolist(), before[other].tolist(), after[other].tolist(), strict=True)
        return Done(self.version, len(batch), {node: (a, b) for node, a, b in moved})


def _handler(updates: Updates) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def _answer(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _try(self, work: Callable[[], dict[str, Any]]) -> None:
            try:
                self._answer(200, work())
            except Busy:
                self._answer(503, {"error": "too many changes are waiting, try again"})
            except (ValueError, KeyError, TypeError, IndexError) as problem:
                self._answer(400, {"error": str(problem) or "bad request"})

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            if url.path == "/health":
                self._answer(200, {"version": updates.version, "nodes": len(updates.labels)})
            elif url.path == "/predict":
                self._try(lambda: self._predict(parse_qs(url.query)["nodes"][0]))
            else:
                self._answer(404, {"error": "not found"})

        def _predict(self, wanted: str) -> dict[str, Any]:
            labels, nodes = updates.labels, [int(n) for n in wanted.split(",")]
            if min(nodes) < 0:
                raise ValueError("nodes are numbered from 0")
            return {"predictions": {n: int(labels[n]) for n in nodes}}

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path == "/update":
                self._try(lambda: self._update(body))
            else:
                self._answer(404, {"error": "not found"})

        def _update(self, body: bytes) -> dict[str, Any]:
            start = time.perf_counter()
            asked = json.loads(body)
            nodes, x = torch.tensor(asked["nodes"], dtype=torch.long), torch.tensor(asked["x"]).float()
            done = updates.change(nodes, x).result(timeout=30)
            return {
                "version": done.version,
                "changes_made_together": done.together,
                "new_predictions": {node: after for node, (_, after) in done.moved.items()},
                "ms": round(1000 * (time.perf_counter() - start), 2),
            }

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return Handler


def server(updates: Updates, port: int, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    class Server(ThreadingHTTPServer):
        request_queue_size = 256
        daemon_threads = True

    return Server((host, port), _handler(updates))

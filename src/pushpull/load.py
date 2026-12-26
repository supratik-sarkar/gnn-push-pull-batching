"""Send changes to the service at random moments, and time each one from the moment when it was due.

Runs in a process of its own: python -m pushpull.load PORT RATE SECONDS < papers.json
"""

from __future__ import annotations

import http.client
import json
import random
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

LOCAL = threading.local()


def send(port: int, body: bytes, due: float) -> tuple[float, int]:
    """Milliseconds since ``due``, also if the sender was late, and how many changes were made together."""
    if not hasattr(LOCAL, "line"):
        LOCAL.line = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    LOCAL.line.request("POST", "/update", body)
    reply = LOCAL.line.getresponse()
    answer = json.loads(reply.read())
    if reply.status != 200:
        raise RuntimeError(answer["error"])
    return 1000 * (time.perf_counter() - due), int(answer["changes_made_together"])


def main() -> None:
    port, rate, seconds = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    bodies = [json.dumps(change).encode() for change in json.load(sys.stdin)]
    chance = random.Random(0)
    due, start = 0.0, time.perf_counter() + 0.5
    waiting: list[Future[tuple[float, int]]] = []
    with ThreadPoolExecutor(128) as pool:
        while (due := due + chance.expovariate(rate)) < seconds:
            time.sleep(max(0.0, start + due - time.perf_counter()))
            waiting.append(pool.submit(send, port, bodies[len(waiting) % len(bodies)], start + due))
        answers = [w.result() for w in waiting]
    took = sorted(ms for ms, _ in answers)
    json.dump(
        {
            "changes": len(took),
            "p50_ms": round(took[len(took) // 2], 1),
            "p95_ms": round(took[int(len(took) * 0.95)], 1),
            "changes_made_together": round(sum(n for _, n in answers) / len(answers), 1),
            "all_answered_after_s": round(time.perf_counter() - start, 1),
        },
        sys.stdout,
    )


if __name__ == "__main__":
    main()

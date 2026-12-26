"""pushpull demo | serve | bench | plot"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor

from .batching import budget_batches, fixed_batches
from .gcn import GCN, LiveGCN
from .graph import Graph

RESULTS = Path("docs/results/benchmark.json")


def network(people: int, links: int) -> tuple[GCN, Graph, Tensor, torch.Generator]:
    """A made-up network, with a graph neural network that has random weights."""
    generator = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    source, target = (torch.randint(people, (links,), generator=generator) for _ in range(2))
    graph, x = Graph.from_edges(source, target, people), torch.randn(people, 64, generator=generator)
    return GCN([64, 64, 16]).requires_grad_(False), graph, x, generator


def serve(port: int) -> None:
    from .serve import Updates, server

    model, graph, x, _ = network(100_000, 1_000_000)
    updates = Updates(LiveGCN(model, graph, x))
    print(f"http://127.0.0.1:{port}  100,000 nodes with 64 numbers each. Stop with Ctrl+C", flush=True)
    try:
        server(updates, port).serve_forever()
    except KeyboardInterrupt:
        updates.close()


def demo() -> None:
    """Works offline: a made-up network of 100,000 people and 1,000,000 links."""
    people, links = 100_000, 1_000_000
    model, graph, x, generator = network(people, links)
    print(f"A network of {people:,} people and {links:,} links, and a graph neural network with 2 layers.\n")
    times = []
    for _ in range(3):
        start = time.perf_counter()
        live = LiveGCN(model, graph, x)
        times.append(1000 * (time.perf_counter() - start))
    print(f"  everyone, from the start      {min(times):8.1f} ms")
    for count in (1, 10, 100):
        times = []
        for _ in range(4):
            who = torch.randperm(people, generator=generator)[:count]
            start = time.perf_counter()
            changed = live.update(who, torch.randn(count, 64, generator=generator), "push")
            times.append(1000 * (time.perf_counter() - start))
        print(f"  after {count:3} changed: push only  {min(times):8.1f} ms   {len(changed):6,} outputs moved")
    gap = (live.output - model(graph, live.inputs[0])).abs().max()
    print(f"\n  largest difference from starting again: {gap:.0e}")

    sizes = [
        (int(n), 3 * int(n))
        for n in (torch.randn(5000, generator=generator).mul(0.5).exp() * 25).clamp(4, 220)
    ]
    print("\n5,000 small graphs in batches of at most 2,048 nodes.\n")
    for name, plan in (
        ("9 graphs in every batch", list(fixed_batches(sizes, 9))),
        ("filled up to the limit", list(budget_batches(sizes, 2048, 8192))),
    ):
        full = sum(n for n, _ in sizes) / (2048 * len(plan))
        print(f"  {name:25} {len(plan):4} batches, {full:4.0%} full")


def main() -> None:
    warnings.filterwarnings("ignore", message="Sparse CSR tensor support")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["demo", "serve", "bench", "plot"],
        help="demo and serve work offline; bench downloads 117 MB once and measures; plot draws the figures",
    )
    parser.add_argument(
        "--part",
        choices=["updates", "products", "service", "drift", "batches"],
        help="measure only this part",
    )
    parser.add_argument("--port", type=int, default=8000, help="for serve")
    args = parser.parse_args()
    command = args.command
    if command == "demo":
        demo()
    elif command == "serve":
        serve(args.port)
    elif command == "bench":
        from . import bench

        torch.set_num_threads(min(6, torch.get_num_threads()))
        parts: dict[str, Callable[[], object]] = {
            "updates": bench.papers,
            "products": bench.products,
            "service": bench.service,
            "drift": bench.drift,
            "batches": bench.batches,
        }
        out = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
        out["environment"] = bench.environment()
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        for name in [args.part] if args.part else parts:
            print(f"measuring {name}")
            out[name] = parts[name]()
            RESULTS.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {RESULTS}")
    else:
        from .plot import draw

        if not RESULTS.exists():
            parser.error(f"{RESULTS} is missing: run 'pushpull bench' in the project folder first")
        draw(json.loads(RESULTS.read_text(encoding="utf-8")), Path("docs/images"))
        print("wrote docs/images")


if __name__ == "__main__":
    main()

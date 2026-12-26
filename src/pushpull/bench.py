"""Measure both ideas on public data, next to PyTorch Geometric."""

from __future__ import annotations

import json
import platform
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import torch
import torch_geometric
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.loader import DynamicBatchSampler
from torch_geometric.nn import GCNConv
from torch_geometric.utils import k_hop_subgraph

from . import data
from .batching import budget_batches, fixed_batches, join
from .gcn import GCN, LiveGCN, Way
from .graph import Graph
from .serve import Updates, server

WAYS: tuple[Way, ...] = ("full", "pull", "push", "auto")


def _summary(values: list[float], digits: int = 3) -> dict[str, float]:
    return {
        "median": round(statistics.median(values), digits),
        "lowest": round(min(values), digits),
        "highest": round(max(values), digits),
    }


def train(graph: Graph, d: dict[str, Tensor], layers: int, steps: int = 40) -> tuple[GCN, float]:
    torch.manual_seed(0)
    model = GCN([d["x"].shape[1], *[128] * (layers - 1), int(d["y"].max()) + 1])
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(steps):
        optimiser.zero_grad()
        torch.nn.functional.cross_entropy(model(graph, d["x"])[d["train"]], d["y"][d["train"]]).backward()  # type: ignore[no-untyped-call]
        optimiser.step()
    model.requires_grad_(False)
    right = model(graph, d["x"]).argmax(1) == d["y"]
    return model, float(right[d["test"]].float().mean())


class Geometric:
    """The same network in PyTorch Geometric. After a change it runs again on every node that matters."""

    def __init__(self, model: GCN, graph: Graph):
        source, target = (
            graph.into.other,
            torch.repeat_interleave(torch.arange(graph.nodes), graph.into.start.diff()),
        )
        self.edge, self.weight, self.nodes = torch.stack([source, target]), graph.into.weight, graph.nodes
        self.layers = []
        for w, b in model.weights:
            layer = GCNConv(w.shape[1], w.shape[0], normalize=False).requires_grad_(False)
            layer.lin.weight.data, layer.bias.data = w.data, b.data
            self.layers.append(layer)

    def run(self, x: Tensor, edge: Tensor, weight: Tensor) -> Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, edge, weight)
            if i + 1 < len(self.layers):
                x = x.relu()
        return x

    def update(self, x: Tensor, changed: Tensor) -> tuple[Tensor, Tensor]:
        """Outputs that can change lie within L steps of the change, and need inputs from L steps around them."""
        hops = len(self.layers)
        reached, *_ = k_hop_subgraph(changed, hops, self.edge, num_nodes=self.nodes, flow="target_to_source")
        needed, edge, place, mask = k_hop_subgraph(
            reached, hops, self.edge, relabel_nodes=True, num_nodes=self.nodes
        )
        return reached, self.run(x[needed], edge, self.weight[mask])[place]


def papers() -> dict[str, Any]:
    return updates(data.arxiv(), "ogbn-arxiv: 169,343 papers, citations used in both directions")


def products() -> dict[str, Any]:
    return updates(data.computers(), "Amazon Computers: 13,752 products, joined if often bought together")


def updates(d: dict[str, Tensor], name: str, rounds: int = 7) -> dict[str, Any]:
    """Change k random nodes, by swapping in the vectors of k others, and bring the output up to date."""
    graph = Graph.from_edges(d["source"], d["target"], len(d["x"]))
    out: dict[str, Any] = {
        "data": name,
        "edges_with_loops": graph.edge_count,
        "most_neighbours": int(graph.out.degree(torch.arange(graph.nodes)).max()),
        "rounds": rounds,
        "layers": {},
    }
    for layers in (2, 3):
        model, accuracy = train(graph, d, layers)
        geometric = Geometric(model, graph)
        # start from the output of the same code path, so that only a real change moves a node
        live = {way: LiveGCN(model, graph, d["x"]) for way in WAYS}
        rows = {}
        for count in (1, 10, 100, 1000, 10000):
            times: dict[str, list[float]] = {way: [] for way in (*WAYS, "geometric")}
            edges: dict[str, list[float]] = {way: [] for way in WAYS}
            reach, worst = [], 0.0
            generator = torch.Generator().manual_seed(count)
            for turn in range(rounds + 1):
                nodes = torch.randperm(graph.nodes, generator=generator)[:count]
                new = d["x"][torch.randint(graph.nodes, (count,), generator=generator)]
                results: dict[str, Tensor] = {}
                changed = nodes
                for way in WAYS:
                    start = time.perf_counter()
                    changed = live[way].update(nodes, new, way)
                    seconds = time.perf_counter() - start
                    if turn:  # the first round warms up
                        times[way].append(1000 * seconds)
                        edges[way].append(live[way].last_edges / graph.edge_count)
                    results[way] = live[way].output
                x = live["full"].inputs[0]
                if turn <= 3:
                    start = time.perf_counter()
                    reached, output = geometric.update(x, nodes)
                    if turn:
                        times["geometric"].append(1000 * (time.perf_counter() - start))
                    results["geometric"] = results["full"].index_copy(0, reached, output)
                again = model(graph, x)
                worst = max(worst, *(float((r - again).abs().max()) for r in results.values()))
                reach.append(100 * len(changed) / graph.nodes)
            rows[count] = {
                "ms": {k: _summary(v) for k, v in times.items()},
                "edges_read_share": {k: _summary(v, 6) for k, v in edges.items()},
                "nodes_changed_percent": _summary(reach),
                "largest_difference_from_starting_again": worst,
            }
        start_full = [0.0] * rounds
        for i in range(rounds):
            start = time.perf_counter()
            geometric.run(d["x"], geometric.edge, geometric.weight)
            start_full[i] = 1000 * (time.perf_counter() - start)
        out["layers"][layers] = {
            "test_accuracy": accuracy,
            "changed": rows,
            "ms_geometric_all_nodes": _summary(start_full),
        }
    return out


def service(seconds: float = 6) -> dict[str, Any]:
    """Changes arrive over HTTP, one paper each. How long until the caller has the new predictions?"""
    d = data.arxiv()
    graph = Graph.from_edges(d["source"], d["target"], len(d["x"]))
    model, _ = train(graph, d, 2)
    picks = torch.randint(graph.nodes, (2, 8000), generator=torch.Generator().manual_seed(2))
    papers = [
        {"nodes": [node], "x": [[round(v, 4) for v in d["x"][other].tolist()]]}
        for node, other in zip(*picks.tolist(), strict=True)
    ]
    out: dict[str, Any] = {
        "data": "ogbn-arxiv, 2 layers, one paper in every change",
        "seconds_per_rate": seconds,
        "ways": {},
    }
    for way in ("auto", "full"):
        rows = {}
        for rate in (10, 30, 100, 300, 1000):
            updates = Updates(LiveGCN(model, graph, d["x"]), way)
            web = server(updates, 0)
            threading.Thread(target=web.serve_forever, daemon=True).start()
            told = subprocess.run(
                [sys.executable, "-m", "pushpull.load", str(web.server_port), str(rate), str(seconds)],
                input=json.dumps(papers),
                capture_output=True,
                text=True,
                check=True,
            )
            web.shutdown()
            web.server_close()
            updates.close()
            rows[rate] = json.loads(told.stdout)
            print(way, rate, rows[rate])
        out["ways"][way] = rows
    return out


def drift(changes: int = 1000) -> dict[str, float]:
    """Pushed differences add rounding errors. How large do they get?"""
    d = data.arxiv()
    graph = Graph.from_edges(d["source"], d["target"], len(d["x"]))
    model, _ = train(graph, d, 2, 10)
    live = LiveGCN(model, graph, d["x"])
    generator = torch.Generator().manual_seed(1)
    for _ in range(changes):
        nodes = torch.randint(graph.nodes, (1,), generator=generator)
        live.update(nodes, d["x"][torch.randint(graph.nodes, (1,), generator=generator)], "push")
    again = model(graph, live.inputs[0])
    return {
        "updates": changes,
        "largest_difference": float((live.output - again).abs().max()),
        "largest_output": float(again.abs().max()),
        "different_predictions": int((live.output.argmax(1) != again.argmax(1)).sum()),
    }


def batches(room: int = 2048) -> dict[str, Any]:
    """Send 41,127 molecules through a network when no batch may exceed ``room`` atoms."""
    torch.manual_seed(0)
    graphs = data.molecules()
    order = torch.randperm(len(graphs)).tolist()
    graphs = [graphs[i] for i in order]
    sizes = [(len(x), 2 * len(s) + len(x)) for x, s, _ in graphs]  # both directions and a self-loop
    largest, most_edges = max(n for n, _ in sizes), max(e for _, e in sizes)
    edges = 4 * room
    fixed = min(room // largest, edges // most_edges)
    listed = [Data(num_nodes=n) for n, _ in sizes]
    plans: dict[str, Callable[[], list[list[int]]]] = {
        f"{fixed} graphs in every batch": lambda: list(fixed_batches(sizes, fixed)),
        "PyTorch Geometric's dynamic sampler": lambda: [
            b for b in DynamicBatchSampler(listed, max_num=room, mode="node")
        ],
        "one open batch": lambda: list(budget_batches(sizes, room, edges, 1)),
        "four open batches": lambda: list(budget_batches(sizes, room, edges, 4)),
        "sixteen open batches": lambda: list(budget_batches(sizes, room, edges, 16)),
    }
    model = GCN([9, 64, 64, 64]).requires_grad_(False)
    out: dict[str, Any] = {
        "data": "ogbg-molhiv: 41,127 molecules in random order",
        "room_atoms": room,
        "room_edges": edges,
        "average_atoms": round(statistics.mean(n for n, _ in sizes), 1),
        "largest_atoms": largest,
        "plans": {},
    }
    for name, plan in plans.items():
        planning, running = [], []
        for _ in range(3):
            start = time.perf_counter()
            plan_batches = plan()
            planning.append(time.perf_counter() - start)
            start = time.perf_counter()
            for batch in plan_batches:
                x, source, target, _owner = join([graphs[i] for i in batch])
                model(Graph.from_edges(source, target, len(x)), x)
            running.append(time.perf_counter() - start)
        assert sorted(i for b in plan_batches for i in b) == list(range(len(sizes)))
        used = [sum(sizes[i][0] for i in b) for b in plan_batches]
        out["plans"][name] = {
            "batches": len(plan_batches),
            "room_used_percent": round(100 * statistics.mean(used) / room, 1),
            "fullest_batch_atoms": max(used),
            "seconds_planning": _summary(planning),
            "seconds_running": _summary(running),
        }
    return out


def environment() -> dict[str, str | int]:
    return {
        "machine": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "threads": torch.get_num_threads(),
    }

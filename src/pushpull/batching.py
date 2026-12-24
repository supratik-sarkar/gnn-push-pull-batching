"""Group graphs of different sizes into batches.

Memory is reserved for the largest batch that can occur. A fixed number of graphs per batch must leave
room for the largest graphs, so most batches are nearly empty. A budget in nodes and edges fills them.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch
from torch import Tensor

Size = tuple[int, int]  # nodes, edges


def fixed_batches(sizes: Iterable[Size], count: int) -> Iterator[list[int]]:
    """The usual way: ``count`` graphs in every batch, in order."""
    batch: list[int] = []
    for i, _ in enumerate(sizes):
        batch.append(i)
        if len(batch) == count:
            yield batch
            batch = []
    if batch:
        yield batch


def budget_batches(
    sizes: Iterable[Size], nodes: int, edges: int, open_batches: int = 4
) -> Iterator[list[int]]:
    """Put each arriving graph into the fullest open batch with room for it.

    When no open batch has room, the fullest one is finished and a new one is opened. No batch ever
    exceeds ``nodes`` or ``edges``. ``open_batches=1`` fills one batch after the other.
    """
    if open_batches < 1:
        raise ValueError("open_batches must be at least 1")
    waiting: list[tuple[int, int, list[int]]] = []  # nodes used, edges used, graphs
    for i, (n, e) in enumerate(sizes):
        if n > nodes or e > edges:
            raise ValueError(f"graph {i} has {n} nodes and {e} edges, more than a whole batch may hold")
        room = [b for b in waiting if b[0] + n <= nodes and b[1] + e <= edges]
        if room:
            used_nodes, used_edges, graphs = best = max(room, key=lambda b: b[0])
            waiting.remove(best)
        else:
            if len(waiting) == open_batches:
                fullest = max(waiting, key=lambda b: b[0])
                waiting.remove(fullest)
                yield fullest[2]
            used_nodes, used_edges, graphs = 0, 0, []
        waiting.append((used_nodes + n, used_edges + e, [*graphs, i]))
    for _, _, graphs in waiting:
        yield graphs


def join(graphs: list[tuple[Tensor, Tensor, Tensor]]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Lay graphs (x, source, target) side by side as one. Also returns which graph each node came from."""
    count = torch.tensor([len(x) for x, _, _ in graphs])
    shift = torch.cumsum(count, 0) - count
    return (
        torch.cat([x for x, _, _ in graphs]),
        torch.cat([s + o for (_, s, _), o in zip(graphs, shift, strict=True)]),
        torch.cat([t + o for (_, _, t), o in zip(graphs, shift, strict=True)]),
        torch.repeat_interleave(torch.arange(len(graphs)), count),
    )

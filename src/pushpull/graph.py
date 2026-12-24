"""A graph as two sorted edge lists: by target, to pull messages in, and by source, to push them out."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Edges:
    """The neighbours of node v are ``other[start[v]:start[v + 1]]``."""

    start: Tensor
    other: Tensor
    weight: Tensor

    def degree(self, nodes: Tensor) -> Tensor:
        return self.start[nodes + 1] - self.start[nodes]

    def of(self, nodes: Tensor) -> tuple[Tensor, Tensor]:
        """All edges of the given nodes: the position of each one's node in ``nodes``, and its place in the list."""
        count = self.degree(nodes)
        owner = torch.repeat_interleave(torch.arange(len(nodes)), count)
        first = torch.cumsum(count, 0) - count
        return owner, torch.arange(len(owner)) - first[owner] + self.start[nodes][owner]


def _sorted_by(key: Tensor, other: Tensor, weight: Tensor, nodes: int) -> Edges:
    order = torch.argsort(key, stable=True)
    start = torch.zeros(nodes + 1, dtype=torch.long)
    start[1:] = torch.cumsum(torch.bincount(key, minlength=nodes), 0)
    return Edges(start, other[order], weight[order])


@dataclass(frozen=True)
class Graph:
    """Edges carry the weights of a graph convolution, 1 / sqrt(degree of source x degree of target)."""

    nodes: int
    into: Edges
    out: Edges
    matrix: Tensor

    @classmethod
    def from_edges(cls, source: Tensor, target: Tensor, nodes: int, undirected: bool = True) -> Graph:
        """Build a graph. Repeated edges and self-loops are dropped, then one self-loop per node is added."""
        if len(source) and not (
            int(torch.minimum(source, target).min()) >= 0 and int(torch.maximum(source, target).max()) < nodes
        ):
            raise ValueError(f"every edge must join nodes numbered 0 to {nodes - 1}")
        if undirected:
            source, target = torch.cat([source, target]), torch.cat([target, source])
        keep = source != target
        code = torch.unique(target[keep] * nodes + source[keep])
        loop = torch.arange(nodes)
        source, target = torch.cat([code % nodes, loop]), torch.cat([code // nodes, loop])
        degree = torch.bincount(target, minlength=nodes).float()
        weight = degree[source].rsqrt() * degree[target].rsqrt()
        into = _sorted_by(target, source, weight, nodes)
        matrix = torch.sparse_csr_tensor(
            into.start, into.other, into.weight, (nodes, nodes), check_invariants=False
        )
        return cls(nodes, into, _sorted_by(source, target, weight, nodes), matrix)

    @property
    def edge_count(self) -> int:
        return len(self.into.other)

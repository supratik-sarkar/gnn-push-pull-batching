"""A graph convolutional network that can also be updated in place.

One layer turns node vectors h into relu(S h W + b), where S holds the edge weights. After a change in
a few nodes there are three ways to bring a layer up to date:

- full: compute S (h W) again for every node.
- pull: find the nodes that a change can reach, and sum all their incoming messages again.
- push: send only the difference of each changed node along its outgoing edges.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Literal

import torch
from torch import Tensor, nn

from .graph import Graph

Way = Literal["full", "pull", "push", "auto"]


class GCN(nn.Module):
    def __init__(self, sizes: list[int]):
        super().__init__()
        self.layers = nn.Sequential(*(nn.Linear(a, b) for a, b in pairwise(sizes)))

    @property
    def weights(self) -> list[tuple[Tensor, Tensor]]:
        named = dict(self.named_parameters())
        return [(named[f"layers.{i}.weight"], named[f"layers.{i}.bias"]) for i in range(len(self.layers))]

    def forward(self, graph: Graph, x: Tensor) -> Tensor:
        for i, (weight, bias) in enumerate(self.weights):
            x = graph.matrix @ (x @ weight.T) + bias
            if i + 1 < len(self.layers):
                x = x.relu()
        return x


def _number(names: Tensor, nodes: int) -> tuple[Tensor, Tensor]:
    """The different nodes in ``names``, in order, and where each entry stands among them."""
    mark = torch.zeros(nodes, dtype=torch.bool)
    mark[names] = True
    return mark.nonzero().ravel(), (torch.cumsum(mark, 0) - 1)[names]


class LiveGCN:
    """Keeps every layer's result, so that a change in a few nodes costs little."""

    # Above this share of all edges, computing everything again is faster than either update. Measured: see README.
    FULL_ABOVE = 0.1

    def __init__(self, model: GCN, graph: Graph, x: Tensor):
        self.graph = graph
        self.weights = [(w.detach().clone(), b.detach().clone()) for w, b in model.weights]
        self.inputs = [x.clone()]
        self.sums: list[Tensor] = []
        for i in range(len(self.weights)):
            self.sums.append(self._propagate(i))
            self.inputs.append(self._activate(i, self.sums[i]))
        self.last_edges = 0

    @property
    def output(self) -> Tensor:
        return self.inputs[-1]

    def _propagate(self, i: int) -> Tensor:
        return self.graph.matrix @ (self.inputs[i] @ self.weights[i][0].T)

    def _activate(self, i: int, total: Tensor) -> Tensor:
        h = total + self.weights[i][1]
        return h if i + 1 == len(self.weights) else h.relu()

    @torch.no_grad()
    def update(self, nodes: Tensor, x: Tensor, way: Way = "auto") -> Tensor:
        """Give ``nodes`` (no repeats) the new inputs ``x``. Returns the nodes whose output changed."""
        if len(torch.unique(nodes)) != len(nodes):
            raise ValueError("a node appears twice")
        self.last_edges = 0
        before = self.inputs[0][nodes]
        self.inputs[0][nodes] = x
        moved = (x != before).any(1)
        nodes, change = nodes[moved], (x - before)[moved]
        for i in range(len(self.weights)):
            nodes, change = self._update_layer(i, nodes, change, way)
        return nodes

    def _update_layer(self, i: int, nodes: Tensor, change: Tensor, way: Way) -> tuple[Tensor, Tensor]:
        g = self.graph
        out_edges = int(g.out.degree(nodes).sum())
        if way == "auto":
            way = "full" if out_edges > self.FULL_ABOVE * g.edge_count else "push"
        if way == "full":
            self.last_edges += g.edge_count
            self.sums[i] = self._propagate(i)
            new = self._activate(i, self.sums[i])
            difference = new - self.inputs[i + 1]
            self.inputs[i + 1] = new
            touched = difference.any(1).nonzero().ravel()
            return touched, difference[touched]

        owner, place = g.out.of(nodes)
        target = g.out.other[place]
        touched, position = _number(target, g.nodes)
        if way == "push":
            self.last_edges += out_edges
            message = (change @ self.weights[i][0].T)[owner] * g.out.weight[place, None]
            # Add the differences to each other first. One by one, they would drown in a large sum.
            self.sums[i][touched] += torch.zeros(len(touched), message.shape[1]).index_add_(
                0, position, message
            )
        else:
            _, place = g.into.of(touched)
            self.last_edges += len(place)
            needed, position = _number(g.into.other[place], g.nodes)
            start = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(g.into.degree(touched), 0)])
            part = torch.sparse_csr_tensor(
                start, position, g.into.weight[place], (len(touched), len(needed)), check_invariants=False
            )
            self.sums[i][touched] = part @ (self.inputs[i][needed] @ self.weights[i][0].T)
        new = self._activate(i, self.sums[i][touched])
        difference = new - self.inputs[i + 1][touched]
        self.inputs[i + 1][touched] = new
        moved = difference.any(1)
        return touched[moved], difference[moved]

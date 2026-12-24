import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from pushpull.batching import budget_batches, fixed_batches, join
from pushpull.gcn import GCN, LiveGCN
from pushpull.graph import Graph


def random_graph(nodes=300, edges=1200, seed=0):
    g = torch.Generator().manual_seed(seed)
    # squaring favours low numbers, which gives a few nodes very many neighbours
    pick = [(torch.rand(edges, generator=g) ** 2 * nodes).long() for _ in range(2)]
    return pick[0], pick[1], torch.randn(nodes, 8, generator=g)


@pytest.fixture
def setting():
    torch.manual_seed(0)
    source, target, x = random_graph()
    return Graph.from_edges(source, target, len(x)), GCN([8, 16, 16, 4]), x


def test_same_output_as_pytorch_geometric():
    pyg = pytest.importorskip("torch_geometric.nn")
    source, target, x = random_graph()
    keep = source != target
    both = torch.stack([torch.cat([source[keep], target[keep]]), torch.cat([target[keep], source[keep]])])
    both = torch.unique(both, dim=1)
    model = GCN([8, 16, 4])
    h = x
    for i, layer in enumerate(model.layers):
        theirs = pyg.GCNConv(layer.in_features, layer.out_features)
        theirs.lin.weight.data, theirs.bias.data = layer.weight.data, layer.bias.data
        h = theirs(h, both)
        h = h.relu() if i == 0 else h
    torch.testing.assert_close(model(Graph.from_edges(source, target, len(x)), x), h, atol=1e-5, rtol=0)


def test_weights_and_both_edge_lists_match_the_dense_matrix():
    source, target, _ = random_graph(40, 100)
    g = Graph.from_edges(source, target, 40)
    a = torch.zeros(40, 40)
    a[target, source] = a[source, target] = 1
    a.fill_diagonal_(1)
    d = a.sum(1).rsqrt()
    dense = d[:, None] * a * d
    torch.testing.assert_close(g.matrix.to_dense(), dense)
    owner, place = g.out.of(torch.arange(40))
    pushed = torch.zeros(40, 40).index_put_((g.out.other[place], owner), g.out.weight[place])
    torch.testing.assert_close(pushed, dense)


@pytest.mark.parametrize("way", ["push", "pull", "full", "auto"])
def test_an_update_equals_starting_again(setting, way):
    graph, model, x = setting
    live = LiveGCN(model, graph, x)
    g = torch.Generator().manual_seed(1)
    for count in (1, 5, 80):
        nodes = torch.randperm(len(x), generator=g)[:count]
        x = x.index_copy(0, nodes, torch.randn(count, 8, generator=g))
        old = live.output.clone()
        changed = live.update(nodes, x[nodes], way)
        torch.testing.assert_close(live.output, model(graph, x), atol=1e-5, rtol=0)
        same = torch.ones(len(x), dtype=torch.bool)
        same[changed] = False
        assert torch.equal(live.output[same], old[same])


def test_nothing_happens_without_a_change(setting):
    graph, model, x = setting
    live = LiveGCN(model, graph, x)
    nodes = torch.tensor([3, 4])
    assert len(live.update(nodes, x[nodes], "push")) == 0 and live.last_edges == 0
    assert len(live.update(torch.tensor([], dtype=torch.long), x[:0])) == 0


def test_errors_are_clear(setting):
    graph, model, x = setting
    with pytest.raises(ValueError, match="twice"):
        LiveGCN(model, graph, x).update(torch.tensor([1, 1]), x[:2])
    with pytest.raises(ValueError, match="numbered 0 to 2"):
        Graph.from_edges(torch.tensor([0]), torch.tensor([3]), 3)
    with pytest.raises(ValueError, match="graph 1 has 9 nodes"):
        list(budget_batches([(2, 2), (9, 2)], 8, 8))


sizes = st.lists(st.tuples(st.integers(1, 20), st.integers(0, 40)), max_size=60)


@settings(deadline=None)
@given(sizes, st.integers(1, 6))
def test_batches_hold_every_graph_once_and_stay_within_the_budget(sizes, open_batches):
    batches = list(budget_batches(sizes, 32, 64, open_batches))
    assert sorted(i for b in batches for i in b) == list(range(len(sizes)))
    for b in batches:
        assert b and sum(sizes[i][0] for i in b) <= 32 and sum(sizes[i][1] for i in b) <= 64
    assert [i for b in fixed_batches(sizes, 7) for i in b] == list(range(len(sizes)))


def test_joined_graphs_do_not_mix():
    model = GCN([8, 16, 4])
    parts = []
    for seed, nodes in enumerate((5, 9, 3)):
        source, target, x = random_graph(nodes, 2 * nodes, seed)
        parts.append((x, source, target))
    x, source, target, owner = join(parts)
    together = model(Graph.from_edges(source, target, len(x)), x)
    apart = torch.cat([model(Graph.from_edges(s, t, len(p)), p) for p, s, t in parts])
    torch.testing.assert_close(together, apart, atol=1e-6, rtol=0)
    assert np.array_equal(np.bincount(owner), [5, 9, 3])

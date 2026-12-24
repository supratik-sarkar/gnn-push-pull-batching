# Push-pull graph neural networks

When a few nodes of a graph change, bring a graph neural network's output up to date without computing everything again.

[![CI](https://github.com/supratik-sarkar/gnn-push-pull-batching/actions/workflows/ci.yml/badge.svg)](https://github.com/supratik-sarkar/gnn-push-pull-batching/actions/workflows/ci.yml)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/updates-dark.png">
  <img src="docs/images/updates-light.png" alt="Time to bring every prediction up to date on 169,343 papers. After one change, push takes 2 ms, pull 9 ms, computing everything 52 ms and PyTorch Geometric's subgraph 145 ms. With 10,000 changes, choosing for each layer (auto) is fastest at 43 ms; computing everything takes 60 ms." width="620">
</picture>

## Why this matters

A graph neural network describes each node by its neighbours: a paper by the papers it cites, an account by its payments. Graphs keep changing, but the usual code starts from the beginning each time. Most of that work gives the same answer as before.

## Three ways to update

```mermaid
flowchart LR
    C([some nodes change]) --> Q{how many edges<br/>leave them?}
    Q -- few --> P[push the difference<br/>along those edges]
    Q -- many --> F[compute the<br/>whole layer]
    P --> N[nodes that really<br/>changed]
    F --> N
    N -- next layer --> Q
```

| Way | What it does | Same as starting again? |
|---|---|---|
| **push** | Each changed node sends the difference along its outgoing edges | Up to rounding |
| **pull** | Each node that a change can reach sums all its incoming messages again | Yes: the same messages, added in the same order |
| **full** | The whole layer | It is starting again |
| **auto** | push below 10% of the edges, full above, chosen for each layer | Up to rounding |

The code is short: [the graph](src/pushpull/graph.py), [the network](src/pushpull/gcn.py), [the batches](src/pushpull/batching.py).

## Results

Citations between 169,343 papers ([ogbn-arxiv](https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv)). Median milliseconds of 7 rounds on an Apple M4 Pro with 6 threads. Bold marks the fastest way in each row. For up to 100 changes auto chose push in every layer, so both are bold: they ran the same code, and the gap between them is timing noise.

| Papers changed | Outputs that move, 2 layers | push | pull | auto | full |
|---:|---:|---:|---:|---:|---:|
| 1 | 3% | **2.1** | 8.6 | **2.0** | 52 |
| 10 | 15% | **9.5** | 25 | **8.9** | 53 |
| 100 | 31% | **13** | 43 | **13** | 54 |
| 1,000 | 57% | 39 | 77 | **23** | 55 |
| 10,000 | 86% | 84 | 91 | **43** | 60 |

- **One change goes far.** The best-connected paper has 13,161 neighbours. With 3 layers, one changed paper moves 23% of all outputs, and push gains less: 11 ms against 95 ms. With 10,000 changes and 3 layers, push is the slowest way (253 ms against 92 ms).
- **Rounding errors stay small.** After 1,000 updates the largest difference was 0.0001, for outputs up to 63. No prediction changed.

### Compared with PyTorch Geometric

[PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric) 2.8.1 runs the same weights, in its default edge-list form.

| Task | PyTorch Geometric | Here |
|---|---:|---:|
| Everything, 2 layers | 183 ms | 52 ms |
| After one change, only the part that matters | 145 ms | 2.1 ms |
| Fill batches of 2,048 nodes with 41,127 molecules | 516 batches, 99.3% full | 513 batches, 99.9% full |
| Run those batches | 0.82 s | 0.82 s |

The first row is the median of 7 runs for both. In the second row the code here was timed 7 times and PyTorch Geometric 3 times, on the first 3 of the same 7 changes. The last row was timed 3 times for both.

For the second row PyTorch Geometric cuts out the neighbourhood with `k_hop_subgraph` and runs the network on that. It keeps nothing between two runs, which saves memory: the code here stores every layer.

For the batches, its dynamic sampler is just as good. Both leave the usual fixed number of graphs behind: to be sure that the largest molecules fit, a batch may hold only 9 graphs. That gives 4,570 batches that are 11% full, and takes 1.04 s.

Every number is in [`docs/results/benchmark.json`](docs/results/benchmark.json). `make bench` measures them again.

## Quick start

You need Python 3.12 or 3.13. The first run installs PyTorch into `.venv`; after that the demo works offline, without a GPU.

```bash
git clone https://github.com/supratik-sarkar/gnn-push-pull-batching.git
cd gnn-push-pull-batching
make demo
```

```text
A network of 100,000 people and 1,000,000 links, and a graph neural network with 2 layers.

  everyone, from the start          28.1 ms
  after   1 changed: push only       0.6 ms      324 outputs moved
  after  10 changed: push only       1.4 ms    3,958 outputs moved
  after 100 changed: push only       3.2 ms   33,322 outputs moved

  largest difference from starting again: 5e-08
```

In your own code:

```python
import torch
from pushpull.gcn import GCN, LiveGCN
from pushpull.graph import Graph

graph = Graph.from_edges(torch.tensor([0, 1, 2]), torch.tensor([1, 2, 3]), nodes=5)
live = LiveGCN(GCN([8, 16, 2]), graph, torch.randn(5, 8))
changed = live.update(torch.tensor([0]), torch.randn(1, 8))
print(changed)  # node 0 and those up to two steps away: 0, 1, 2
```

| Command | What it does |
|---|---|
| `make demo` | Updates a made-up network, offline |
| `make test` | Checks every way against starting again and against PyTorch Geometric |
| `make bench` | Downloads 85 MB once, measures and draws the figure |
| `make lint` | Style and type checks |

## A rounding error worth knowing

Adding thousands of small differences one by one to a large sum loses digits. On a paper with 13,161 neighbours that error grows with every update. `push` therefore adds the differences to each other first, and then once to the sum.

## Limits

- Node values may change, the edges may not. Adding a link changes the weights of all edges around it.
- Graph convolutions only. Attention needs its weights again after each change, so differences cannot simply be added.
- Every layer's result stays in memory.
- The networks were trained for 40 steps to have realistic weights. They get 53% of the test papers right and are not meant as good classifiers.
- The 10% limit for `auto` was chosen on this machine and this graph.

## Related work

Choosing between push and pull comes from graph search: Beamer, Asanović and Patterson, [Direction-Optimizing Breadth-First Search](https://doi.org/10.1109/SC.2012.50) (2012). The data sets are from the [Open Graph Benchmark](https://ogb.stanford.edu) (ogbn-arxiv: ODC-BY, ogbg-molhiv: MIT) and are downloaded, not included. The network is the [graph convolution of Kipf and Welling](https://arxiv.org/abs/1609.02907).

See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under [MIT](LICENSE).

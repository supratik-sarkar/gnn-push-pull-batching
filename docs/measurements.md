# Measurements

On an Apple M4 Pro with 6 threads. The table for the graph of papers is in the [main page](../README.md#results). `make bench` repeats everything and writes [`benchmark.json`](results/benchmark.json).

## The service at other rates

The panel on the main page shows 1,000 changes per second. This has all five rates.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/service-dark.png">
  <img src="images/service-light.png" alt="Time from a change to the new predictions, over HTTP, for 10 to 1,000 changes per second. Updating only what changed takes 4 to 13 ms in the median. Computing everything again takes 66 to 78 ms, and 222 ms at 1,000 changes per second." width="620">
</picture>

## On a small, dense graph it gains less

13,752 products, joined if they are often bought together ([Amazon Computers](https://github.com/shchur/gnn-benchmark)). Here a node has 36 neighbours on average, and changes spread fast.

| Products changed | Outputs that move, 2 layers | push | pull | auto | full |
|---:|---:|---:|---:|---:|---:|
| 1 | 2% | **0.3** | 1.0 | **0.3** | 15 |
| 10 | 51% | **1.9** | 7.5 | **1.8** | 15 |
| 100 | 88% | **5.2** | 15 | **5.6** | 16 |
| 1,000 | 96% | 11 | 22 | **9.0** | 16 |
| 10,000 | 99% | 37 | 27 | **19** | **19** |

With 3 layers, 10 changed products already move 92% of the outputs, and `auto` is 3 times as fast as starting again instead of 50 times. When most products change, there is nothing to gain.

## Compared with PyTorch Geometric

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

## A rounding error worth knowing

Adding thousands of small differences one by one to a large sum loses digits. On a paper with 13,161 neighbours that error grows with every update. `push` therefore adds the differences to each other first, and then once to the sum.

## In your own code

```python
import torch
from pushpull.gcn import GCN, LiveGCN
from pushpull.graph import Graph

graph = Graph.from_edges(torch.tensor([0, 1, 2]), torch.tensor([1, 2, 3]), nodes=5)
live = LiveGCN(GCN([8, 16, 2]), graph, torch.randn(5, 8))
changed = live.update(torch.tensor([0]), torch.randn(1, 8))
print(changed)  # node 0 and those up to two steps away: 0, 1, 2
```

## Related work

Choosing between push and pull comes from graph search: Beamer, Asanović and Patterson, [Direction-Optimizing Breadth-First Search](https://doi.org/10.1109/SC.2012.50) (2012). The data sets are from the [Open Graph Benchmark](https://ogb.stanford.edu) (ogbn-arxiv: ODC-BY, ogbg-molhiv: MIT) and from [Shchur et al.](https://arxiv.org/abs/1811.05868) (Amazon Computers: MIT). They are downloaded, not included. The network is the [graph convolution of Kipf and Welling](https://arxiv.org/abs/1609.02907).

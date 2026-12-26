# Push-pull graph neural networks

For graphs that change every second: products, papers, people or sensors, and the links between them. When a few nodes change, this brings every prediction up to date without computing the whole graph again.

[![CI](https://github.com/supratik-sarkar/gnn-push-pull-batching/actions/workflows/ci.yml/badge.svg)](https://github.com/supratik-sarkar/gnn-push-pull-batching/actions/workflows/ci.yml)

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/panel-phone-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/panel-phone-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/panel-dark.svg">
  <img src="docs/images/panel-light.svg" alt="Animated result. Median wait for new predictions at 1,000 changes per second on a graph of 169,343 papers: 5 ms when only what changed is updated, 222 ms when everything is computed again." width="860">
</picture>

**With 1,000 changes a second on a graph of 169,343 papers, a caller has the new predictions after 5 ms. Computing everything again takes 222 ms.**

```bash
git clone https://github.com/supratik-sarkar/gnn-push-pull-batching.git
cd gnn-push-pull-batching
make demo         # offline, on a processor
```

## When to use it

Use it when a graph convolution has to stay up to date and few nodes change at a time. Compute everything again when most of the graph changes, when once an hour is enough, or when memory is short: every layer's result is kept.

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

## The update service

```bash
.venv/bin/pushpull serve          # a made-up graph of 100,000 nodes, on port 8000
curl -s localhost:8000/update -d "{\"nodes\": [3], \"x\": [[$(seq -s, 64 | sed 's/,$//')]]}"
curl -s "localhost:8000/predict?nodes=3,4"
```

Changes that arrive during an update wait, and the next update takes them together. There is no timer to set. At 1,000 changes a second, one update holds about 4 of them. Readers never wait and never see half an update. The code: [`serve.py`](src/pushpull/serve.py).

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/updates-dark.png">
  <img src="docs/images/updates-light.png" alt="Time to bring every prediction up to date on 169,343 papers. After one change, push takes 2 ms, pull 9 ms, computing everything 52 ms and PyTorch Geometric's subgraph 145 ms. With 10,000 changes, choosing for each layer (auto) is fastest at 43 ms; computing everything takes 60 ms." width="620">
</picture>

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

- **A small, dense graph gains less.** On 13,752 products with 36 neighbours each, 10 changes already move 51% of the outputs. Updating them takes 2 ms instead of 15.
- **PyTorch Geometric** 2.8.1, which keeps nothing between runs, needs 145 ms after one change and 183 ms for everything.

The [measurements](docs/measurements.md) have both tables, the batches of small graphs, and a rounding error worth knowing. Every number is in [`docs/results/benchmark.json`](docs/results/benchmark.json). `make bench` measures them again.

## Try it

You need Python 3.12 or 3.13. The first run installs PyTorch into `.venv`; after that the demo works offline, without a GPU.

```text
A network of 100,000 people and 1,000,000 links, and a graph neural network with 2 layers.

  everyone, from the start          28.1 ms
  after   1 changed: push only       0.6 ms      324 outputs moved
  after  10 changed: push only       1.4 ms    3,958 outputs moved
  after 100 changed: push only       3.2 ms   33,322 outputs moved

  largest difference from starting again: 5e-08
```

| Command | What it does |
|---|---|
| `make demo` | Updates a made-up network, offline |
| `make test` | Checks every way against starting again and against PyTorch Geometric |
| `make bench` | Downloads 117 MB once, measures and draws the figures (about 6 minutes) |
| `make lint` | Style and type checks |

## Limits

- Node values may change, the edges may not. Adding a link changes the weights of all edges around it.
- Graph convolutions only. Attention needs its weights again after each change, so differences cannot simply be added.
- Every layer's result stays in memory.
- The networks were trained for 40 steps to have realistic weights. They get 53% of the test papers right and are not meant as good classifiers.
- The 10% limit for `auto` was chosen on this machine and the graph of papers.
- The service is a small example: one process, no sign-in, nothing stored on disk. The load came from the same machine.

Choosing between push and pull comes from graph search ([Beamer, Asanović and Patterson, 2012](https://doi.org/10.1109/SC.2012.50)). See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under [MIT](LICENSE).

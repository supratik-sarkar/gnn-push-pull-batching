import json
import threading
import urllib.error
import urllib.request

import pytest
import torch

from pushpull.gcn import GCN, LiveGCN
from pushpull.graph import Graph
from pushpull.serve import Busy, Updates, server


@pytest.fixture
def setting():
    torch.manual_seed(0)
    graph = Graph.from_edges(torch.randint(300, (1200,)), torch.randint(300, (1200,)), 300)
    model, x = GCN([8, 16, 4]).requires_grad_(False), torch.randn(300, 8)
    updates = Updates(LiveGCN(model, graph, x))
    yield model, graph, x, updates
    updates.close()


def test_many_writers_at_once_end_where_starting_again_ends(setting):
    model, graph, x, updates = setting
    x = x.clone()
    new = torch.randn(300, 8)

    def writer(part):
        for node in range(part, 300, 8):
            updates.change(torch.tensor([node]), new[node : node + 1]).result(timeout=10)

    threads = [threading.Thread(target=writer, args=(part,)) for part in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    torch.testing.assert_close(updates._live.output, model(graph, new), atol=1e-5, rtol=0)
    assert torch.equal(updates.labels, model(graph, new).argmax(1))


def test_changes_that_wait_are_made_together_and_the_last_one_counts(setting):
    model, graph, x, updates = setting
    hold, started = threading.Event(), threading.Event()
    update = updates._live.update

    def slow(*args):
        started.set()
        hold.wait(10)
        return update(*args)

    updates._live.update = slow
    first = updates.change(torch.tensor([1]), torch.ones(1, 8))
    started.wait(10)
    others = [updates.change(torch.tensor([node]), torch.full((1, 8), v)) for node, v in ((2, 5.0), (2, 7.0))]
    hold.set()
    assert first.result(10).together == 1
    assert [o.result(10).together for o in others] == [2, 2]
    assert updates.version == 2
    x = x.clone()
    x[1], x[2] = 1, 7
    torch.testing.assert_close(updates._live.output, model(graph, x), atol=1e-5, rtol=0)


def test_it_says_no_when_too_many_wait(setting):
    *_, updates = setting
    updates._room = 0
    with pytest.raises(Busy):
        updates.change(torch.tensor([1]), torch.ones(1, 8))


@pytest.mark.parametrize(
    ("body", "says"),
    [
        ({"nodes": [300], "x": [[0] * 8]}, "numbered 0 to 299"),
        ({"nodes": [1], "x": [[0] * 7]}, "8 numbers"),
        ({"nodes": [1, 1], "x": [[0] * 8] * 2}, "twice"),
        ({"nodes": [1], "x": [[float("nan")] * 8]}, "finite"),
        ({"nodes": [1]}, "x"),
    ],
)
def test_http(setting, body, says):
    model, graph, x, updates = setting
    web = server(updates, 0)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    site = f"http://127.0.0.1:{web.server_port}"

    def post(data):
        request = urllib.request.Request(site + "/update", json.dumps(data).encode())
        return json.load(urllib.request.urlopen(request, timeout=10))

    with pytest.raises(urllib.error.HTTPError) as refused:
        post(body)
    assert refused.value.code == 400
    assert says in json.load(refused.value)["error"]

    reply = post({"nodes": [4], "x": [[3.0] * 8]})
    x = x.clone()
    x[4] = 3
    before, after = model(graph, setting[2]).argmax(1), model(graph, x).argmax(1)
    assert reply["version"] == 1
    expected = {str(n): int(after[n]) for n in (before != after).nonzero().ravel().tolist()}
    assert reply["new_predictions"] == expected
    with urllib.request.urlopen(site + "/predict?nodes=4,5", timeout=10) as answer:
        assert json.load(answer)["predictions"] == {"4": int(after[4]), "5": int(after[5])}
    web.shutdown()
    web.server_close()

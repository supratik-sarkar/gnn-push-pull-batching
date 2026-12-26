"""Three public graph data sets, downloaded once and checked.

ogbn-arxiv is under ODC-BY 1.0, ogbg-molhiv under the MIT licence. See https://ogb.stanford.edu.
Amazon Computers comes from https://github.com/shchur/gnn-benchmark, under the MIT licence.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor

FOLDER = Path("data")
OGB = "https://snap.stanford.edu/ogb/data/"
SHCHUR = "https://raw.githubusercontent.com/shchur/gnn-benchmark/1e72912a0810cdf27ae54fd589a3b43358a2b161/data/npz/"
FILES = {
    "arxiv": (
        OGB + "nodeproppred/arxiv.zip",
        "49f85c801589ecdcc52cfaca99693aaea7b8af16a9ac3f41dd85a5f3193fe276",
    ),
    "hiv": (
        OGB + "graphproppred/csv_mol_download/hiv.zip",
        "47d747664b9e1653de5aac99bf26c015d88a3daa474f5a32f3fe5c014111375b",
    ),
    "computers": (
        SHCHUR + "amazon_electronics_computers.npz",
        "736ba1d9fd85eac2da83a5ad25c463f04b0031a6ca01563f90a7099d9e8ffb2c",
    ),
}


def fetch(name: str) -> Path:
    url, expected = FILES[name]
    path = FOLDER / f"{name}{Path(url).suffix}"
    if not path.exists():
        print(f"downloading {url}")
        FOLDER.mkdir(exist_ok=True)
        part = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as reply, part.open("wb") as out:
            shutil.copyfileobj(reply, out)
        part.replace(path)
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != expected:
        raise RuntimeError(f"{path} is not the expected file (SHA-256 {found}). Delete it and try again")
    return path


def _table(name: str, inside: str, kind: Any) -> np.ndarray[Any, Any]:
    with zipfile.ZipFile(fetch(name)) as z, z.open(f"{name}/{inside}.csv.gz") as f:
        return pd.read_csv(f, header=None, compression="gzip", dtype=kind).to_numpy()


def arxiv() -> dict[str, Tensor]:
    """169,343 papers and who cites whom: 128 numbers per paper, 40 subjects."""
    cache = FOLDER / "arxiv.pt"
    if not cache.exists():
        edge = torch.from_numpy(_table("arxiv", "raw/edge", np.int64))
        data = {
            "source": edge[:, 0].contiguous(),
            "target": edge[:, 1].contiguous(),
            "x": torch.from_numpy(_table("arxiv", "raw/node-feat", np.float32)),
            "y": torch.from_numpy(_table("arxiv", "raw/node-label", np.int64)).ravel(),
            **{
                part: torch.from_numpy(_table("arxiv", f"split/time/{part}", np.int64)).ravel()
                for part in ("train", "valid", "test")
            },
        }
        torch.save(data, cache)
    loaded: dict[str, Tensor] = torch.load(cache, weights_only=True)
    return loaded


def computers() -> dict[str, Tensor]:
    """13,752 products and which are bought together: 767 words of their reviews, 10 kinds."""
    with np.load(fetch("computers"), allow_pickle=False) as z:
        x = np.zeros(z["attr_shape"], np.float32)
        x[np.repeat(np.arange(len(x)), np.diff(z["attr_indptr"])), z["attr_indices"]] = z["attr_data"]
        source = np.repeat(np.arange(len(x)), np.diff(z["adj_indptr"]))
        target = z["adj_indices"].astype(np.int64)
        y = torch.from_numpy(z["labels"])
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))
    return {
        "source": torch.from_numpy(source),
        "target": torch.from_numpy(target),
        "x": torch.from_numpy(x),
        "y": y,
        "train": order[: len(y) * 6 // 10],
        "test": order[len(y) * 8 // 10 :],
    }


def molecules() -> list[tuple[Tensor, Tensor, Tensor]]:
    """41,127 molecules as (x, source, target): atoms joined by bonds, each bond listed once."""
    edge = torch.from_numpy(_table("hiv", "raw/edge", np.int64))
    x = torch.from_numpy(_table("hiv", "raw/node-feat", np.float32))
    nodes = _table("hiv", "raw/num-node-list", np.int64).ravel().tolist()
    edges = _table("hiv", "raw/num-edge-list", np.int64).ravel().tolist()
    return [
        (a, e[:, 0], e[:, 1]) for a, e in zip(torch.split(x, nodes), torch.split(edge, edges), strict=True)
    ]

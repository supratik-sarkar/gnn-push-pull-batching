"""Two public graph data sets from the Open Graph Benchmark, downloaded once and checked.

ogbn-arxiv is under ODC-BY 1.0, ogbg-molhiv under the MIT licence. See https://ogb.stanford.edu.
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
SITE = "https://snap.stanford.edu/ogb/data/"
FILES = {
    "arxiv": ("nodeproppred/arxiv.zip", "49f85c801589ecdcc52cfaca99693aaea7b8af16a9ac3f41dd85a5f3193fe276"),
    "hiv": (
        "graphproppred/csv_mol_download/hiv.zip",
        "47d747664b9e1653de5aac99bf26c015d88a3daa474f5a32f3fe5c014111375b",
    ),
}


def fetch(name: str) -> Path:
    path, expected = FOLDER / f"{name}.zip", FILES[name][1]
    if not path.exists():
        print(f"downloading {SITE}{FILES[name][0]}")
        FOLDER.mkdir(exist_ok=True)
        part = path.with_suffix(".part")
        with urllib.request.urlopen(SITE + FILES[name][0], timeout=60) as reply, part.open("wb") as out:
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


def molecules() -> list[tuple[Tensor, Tensor, Tensor]]:
    """41,127 molecules as (x, source, target): atoms joined by bonds, each bond listed once."""
    edge = torch.from_numpy(_table("hiv", "raw/edge", np.int64))
    x = torch.from_numpy(_table("hiv", "raw/node-feat", np.float32))
    nodes = _table("hiv", "raw/num-node-list", np.int64).ravel().tolist()
    edges = _table("hiv", "raw/num-edge-list", np.int64).ravel().tolist()
    return [
        (a, e[:, 0], e[:, 1]) for a, e in zip(torch.split(x, nodes), torch.split(edge, edges), strict=True)
    ]

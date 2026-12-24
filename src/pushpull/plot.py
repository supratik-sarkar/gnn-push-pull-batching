"""Draw the figures from the recorded results, for light and dark pages."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

THEMES = {
    "light": {
        "back": "#ffffff",
        "ink": "#1f2328",
        "soft": "#59636e",
        "grid": "#d8dee4",
        "a": "#2a78d6",
        "b": "#eb6834",
        "c": "#1baf7a",
        "d": "#1f2328",
    },
    "dark": {
        "back": "#0d1117",
        "ink": "#f0f6fc",
        "soft": "#9ba6b1",
        "grid": "#30363d",
        "a": "#3987e5",
        "b": "#d95926",
        "c": "#199e70",
        "d": "#f0f6fc",
    },
}


def draw(results: dict[str, Any], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
    rows = results["updates"]["layers"]["2"]["changed"]
    changed = [int(k) for k in rows]
    for theme, c in THEMES.items():
        fig, ax = plt.subplots(figsize=(6.2, 3.9), facecolor=c["back"])
        ax.set_facecolor(c["back"])
        for way, name, colour in (
            ("geometric", "PyTorch Geometric,\nonly what matters", "soft"),
            ("full", "everything again", "b"),
            ("pull", "pull", "c"),
            ("auto", "auto", "d"),
            ("push", "push", "a"),
        ):
            value = [r["ms"][way] for r in rows.values()]
            ax.plot(
                changed,
                [v["median"] for v in value],
                "o--" if way == "auto" else "o-",
                color=c[colour],
                lw=2,
                ms=7,
                mec=c["back"],
                mew=1.5,
            )
            last = way == "auto"  # on the left it lies under the line for push
            at = -1 if last else 0
            ax.annotate(
                name,
                (changed[at], value[at]["median"]),
                (9 if last else -9, 0),
                textcoords="offset points",
                ha="left" if last else "right",
                va="center",
                color=c["ink"],
            )
        ax.set(xscale="log", yscale="log", xlim=(0.004, 60000), xlabel="Papers changed, out of 169,343")
        ax.set_xticks(changed, [f"{n:,}" for n in changed])
        ax.set_yticks([1, 10, 100, 1000], ["1 ms", "10 ms", "100 ms", "1 s"])
        ax.minorticks_off()
        ax.grid(axis="y", color=c["grid"], lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=c["soft"])
        ax.xaxis.label.set_color(c["soft"])
        ax.spines[:].set_visible(False)
        fig.text(0.02, 0.94, "Time to bring every prediction up to date", color=c["ink"], size=13)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(
            folder / f"updates-{theme}.png", dpi=180, facecolor=c["back"], metadata={"Software": None}
        )
        plt.close(fig)

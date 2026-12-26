"""Draw the animated result panel of the README from the stored results: python docs/images/panel.py

Every number and every mark comes from a result file. There is one layout for wide pages and one for phones, and
someone who has asked their system for less motion sees the finished picture.
"""

from __future__ import annotations

import json
import math
import random
from html import escape
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
THEMES = {
    "dark": {"back": "#0b1220", "edge": "#24324a", "ink": "#f1f5f9", "soft": "#9fb0c8", "rest": "#26354d"}
    | {"good": "#2dd4bf", "bad": "#fb7185", "warm": "#fbbf24", "blue": "#60a5fa"},
    "light": {"back": "#ffffff", "edge": "#d5dde8", "ink": "#0f172a", "soft": "#526077", "rest": "#dfe6ef"}
    | {"good": "#0d9488", "bad": "#e11d48", "warm": "#d97706", "blue": "#2563eb"},
}


class Panel:
    """An SVG picture that plays in a loop and rests on its final state."""

    def __init__(self, theme: str, height: int, seconds: float, label: str, width: int = 860) -> None:
        self.color, self.height, self.seconds, self.label = THEMES[theme], height, seconds, label
        self.width = width
        self.parts: list[str] = []
        self.frames: dict[str, str] = {}

    def _name(self, frames: str, rest: str = "") -> str:
        """A class for these key frames. Equal ones share a class."""
        return self.frames.setdefault(frames + "|" + rest, f"a{len(self.frames)}")

    def _at(self, seconds: float) -> str:
        return f"{100 * seconds / self.seconds:.2f}%"

    def show(self, start: float, end: float | None = None, fade: float = 0.12) -> str:
        """Appear at ``start``. With an ``end`` it goes away again and is not part of the final state."""
        a, b = self._at(start), self._at(start + fade)
        if end is None:
            return self._name(f"0%,{a}{{opacity:0}}{b},97%{{opacity:1}}100%{{opacity:0}}")
        hold = "animation-timing-function:step-end"
        early = f"0%{{opacity:0;{hold}}}" if start else ""
        return self._name(f"{early}{a}{{opacity:1;{hold}}}{self._at(end)},100%{{opacity:0}}", "opacity:0")

    def pop(self, start: float) -> str:
        """Appear a little too large and settle."""
        a, b, c = self._at(start), self._at(start + 0.25), self._at(start + 0.5)
        return self._name(
            f"0%,{a}{{opacity:0;transform:scale(.6)}}{b}{{opacity:1;transform:scale(1.12)}}"
            f"{c},97%{{opacity:1;transform:scale(1)}}100%{{opacity:0;transform:scale(1)}}",
            "transform-box:fill-box;transform-origin:center",
        )

    def grow(self, start: float, end: float, side: str = "left") -> str:
        """Become longer, from one side, at an even speed."""
        zero, one = ("scaleY(0)", "scaleY(1)") if side == "bottom" else ("scaleX(0)", "scaleX(1)")
        return self._name(
            f"0%,{self._at(start)}{{transform:{zero}}}{self._at(end)},100%{{transform:{one}}}",
            f"transform-box:fill-box;transform-origin:{side}",
        )

    def add(self, tag: str, motion: str = "", inside: str = "", **values: object) -> None:
        cls = f' class="{motion}"' if motion else ""
        rest = "".join(f' {k.replace("_", "-")}="{self.color.get(str(v), v)}"' for k, v in values.items())
        self.parts.append(f"<{tag}{cls}{rest}>{inside}</{tag}>" if inside else f"<{tag}{cls}{rest}/>")

    def text(
        self, x: float, y: float, words: str, size: int = 16, fill: str = "ink", bold: bool = False,
        anchor: str = "start", motion: str = "",
    ) -> None:  # fmt: skip
        self.add(
            "text", motion, escape(words), x=round(x, 1), y=y, font_size=size, fill=fill,
            font_weight=700 if bold else 400, text_anchor=anchor,
        )  # fmt: skip

    def counter(self, x: float, y: float, steps: list[tuple[float, str]], **look: object) -> None:
        """Show each text from its moment until the next one. The last one stays."""
        for (start, words), after in zip(steps, [*steps[1:], None], strict=True):
            self.text(x, y, words, motion=self.show(start, after[0] if after else None, 0.01), **look)  # type: ignore[arg-type]

    def save(self, name: str) -> None:
        css = "".join(
            f".{n}{{animation:{n} {self.seconds}s linear infinite;{rest}}}@keyframes {n}{{{frames}}}"
            for n, (frames, rest) in ((n, key.split("|")) for key, n in self.frames.items())
        )
        size = f'width="{self.width}" height="{self.height}" viewBox="0 0 {self.width} {self.height}"'
        frame = f'<rect x="1" y="1" width="{self.width - 2}" height="{self.height - 2}" rx="16" '
        frame += f'fill="{self.color["back"]}" '
        frame += f'stroke="{self.color["edge"]}" stroke-width="1.5"/>'
        (HERE / name).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" {size} role="img" font-family="{FONT}">'
            f"<title>{escape(self.label)}</title><style>text{{font-variant-numeric:tabular-nums}}{css}"
            f"@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}</style>{frame}"
            + "".join(self.parts)
            + "</svg>\n",
            encoding="utf-8",
        )


def stored(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def network() -> tuple[list[tuple[float, float]], list[tuple[int, int]]]:
    """A small invented graph, only to show the idea."""
    chance = random.Random(4)
    spots: list[tuple[float, float]] = []
    while len(spots) < 42:
        spot = (chance.uniform(8, 262), chance.uniform(8, 112))
        if all(math.dist(spot, other) > 19 for other in spots):
            spots.append(spot)
    links = set()
    for a, spot in enumerate(spots):
        nearest = sorted(range(42), key=lambda k: math.dist(spot, spots[k]))[1:4]
        links |= {(min(a, b), max(a, b)) for b in nearest}
    return spots, sorted(links)


LABEL = "How long a caller waits for new predictions at 1,000 changes per second"
LANES = [("auto", "Update only what changed", "good"), ("full", "Compute everything again", "bad")]
BEGIN, WHOLE = 0.8, 6.0  # the slower lane takes this many seconds on the screen


def picture(p: Panel, left: float, top: float, everything: bool, fill: str) -> None:
    """The change spreads: to the neighbours, or to all."""
    spots, links = network()
    centre = min(range(42), key=lambda k: math.dist(spots[k], (135, 60)))
    near = {a + b - centre for a, b in links if centre in (a, b)}
    for a, b in links:
        (x1, y1), (x2, y2) = spots[a], spots[b]
        ends = {"x1": left + x1, "y1": top + y1, "x2": left + x2, "y2": top + y2}
        p.add("line", stroke="edge", stroke_width=1.5, **{k: round(v, 1) for k, v in ends.items()})
    for i, (x, y) in enumerate(spots):
        spot = {"cx": round(left + x, 1), "cy": round(top + y, 1)}
        p.add("circle", r=5, fill="rest", **spot)
        if i == centre:
            p.add("circle", p.pop(BEGIN), r=8, fill="warm", **spot)
        elif everything:
            moment = BEGIN + round(WHOLE * math.dist(spots[i], spots[centre]) / 180, 1)
            p.add("circle", p.show(moment), r=6, fill=fill, **spot)
        elif i in near:
            p.add("circle", p.show(BEGIN + 0.1), r=6, fill=fill, **spot)


def race(p: Panel, left: float, top: float, wide: float, name: str, words: str, fill: str) -> None:
    """A bar that grows for as long as a caller waits, and the time next to it."""
    ways = stored("docs/results/benchmark.json")["service"]["ways"]
    wait, slow = (ways[k]["1000"]["p50_ms"] for k in (name, "full"))
    took, steps = WHOLE * wait / slow, 1 if name == "auto" else 40
    p.text(left, top, words, 19, bold=True)
    p.add("rect", x=left, y=top + 20, width=wide, height=22, rx=6, fill="rest")
    bar = max(10, round(wide * wait / slow, 1))
    p.add("rect", p.grow(BEGIN, BEGIN + took), x=left, y=top + 20, width=bar, height=22, rx=5, fill=fill)
    shown = [(BEGIN + took * k / steps, f"{wait * k / steps:.0f} ms") for k in range(1, steps + 1)]
    p.counter(left, top + 90, [(0.0, "0 ms"), *shown], size=40, fill=fill, bold=True)
    if name == "auto":
        p.text(left + 150, top + 87, "done", 18, "soft", motion=p.show(BEGIN + took))


def sooner() -> str:
    ways = stored("docs/results/benchmark.json")["service"]["ways"]
    return f"{ways['full']['1000']['p50_ms'] / ways['auto']['1000']['p50_ms']:.0f}\u00d7 sooner"


def draw(theme: str) -> None:
    p = Panel(theme, 470, 12, LABEL)
    p.text(36, 50, "1,000 changes a second. How old is the answer?", 27, bold=True)
    p.text(
        36, 78, "A graph of 169,343 papers. Median wait for the new predictions, in slow motion.", 16, "soft"
    )
    for n, (name, words, fill) in enumerate(LANES):
        picture(p, 36, 112 + n * 172, name == "full", fill)
        race(p, 340, 134 + n * 172, 484, name, words, fill)
    p.add("line", x1=36, x2=824, y1=424, y2=424, stroke="edge", stroke_width=1.5)
    p.text(36, 450, "The two small graphs only show the idea. The times are measured.", 14, "soft")
    p.text(824, 450, sooner(), 19, "good", True, "end", p.pop(BEGIN + WHOLE))
    p.save(f"panel-{theme}.svg")


def draw_phone(theme: str) -> None:
    p = Panel(theme, 760, 12, LABEL, 400)
    p.text(20, 42, "1,000 changes a second.", 24, bold=True)
    p.text(20, 70, "How old is the answer?", 24, bold=True)
    p.text(20, 98, "169,343 papers. Median wait, slow motion.", 16, "soft")
    for n, (name, words, fill) in enumerate(LANES):
        picture(p, 62, 118 + n * 278, name == "full", fill)
        race(p, 20, 266 + n * 278, 360, name, words, fill)
    p.text(380, 634, sooner(), 24, "good", True, "end", p.pop(BEGIN + WHOLE))
    p.add("line", x1=20, x2=380, y1=674, y2=674, stroke="edge", stroke_width=1.5)
    p.text(20, 704, "The two graphs only show the idea.", 16, "soft")
    p.text(20, 728, "The times are measured.", 16, "soft")
    p.save(f"panel-phone-{theme}.svg")


if __name__ == "__main__":
    for theme in THEMES:
        draw(theme)
        draw_phone(theme)

"""A small SVG writer for the report's charts: no dependencies, and the same input always gives the same bytes.

The look follows one fixed spec:
- 2px lines; dots of 9px with a 2px ring in the surface colour; 95% bands as a 12% wash of the series colour;
- hairline gridlines and axes; dashed lines only for reference values;
- text only in the two ink colours, never in a series colour;
- a light and a dark theme, picked by the viewer's colour scheme.

Series 1 is blue and series 2 orange in both themes. Both pairs pass the colour-vision-deficiency checks for
scatter use (worst protan delta E 26.6 light, 27.5 dark). Orange on white is below 3:1 contrast, so every chart
names its series in text, and every chart has a CSV of exactly what it plots.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from xml.sax.saxutils import escape

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
LIGHT = {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
         "s1": "#257de0", "s2": "#f47230"}
DARK = {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "axis": "#474747",
        "s1": "#338ced", "s2": "#e76624"}
CHAR_WIDTH = 0.56  # mean glyph width of the sans per pixel of font size, to lay out text without a font engine
DOT_R = 4.5
Point = tuple[float, float]


BASE = f"""
svg {{ font-family: {FONT}; }}
.title {{ font-size: 15px; font-weight: 600; }}
.sub, .label {{ font-size: 12px; }}
.tick, .note {{ font-size: 11px; }}
.tick {{ font-variant-numeric: tabular-nums; }}
.grid, .axis {{ stroke-width: 1; }}
.ref {{ stroke-width: 1.5; stroke-dasharray: 6 4; fill: none; }}
.mean {{ stroke-width: 2; stroke-linecap: round; }}
.line {{ fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }}
.band {{ fill-opacity: 0.12; stroke: none; }}
.bar {{ fill-opacity: 0.28; stroke: none; }}
.dot, .open {{ stroke-width: 2; }}
.faint {{ fill-opacity: 0.55; }}
"""


def _colours(c: dict[str, str]) -> str:
    """One theme's colours as plain rules: no CSS variables, which some SVG renderers (librsvg) ignore."""
    rules = [f".bg {{ fill: {c['surface']}; }}", f".title, .label {{ fill: {c['ink']}; }}",
             f".sub, .tick, .note {{ fill: {c['ink2']}; }}", f".grid {{ stroke: {c['grid']}; }}",
             f".axis {{ stroke: {c['axis']}; }}", f".ref {{ stroke: {c['ink2']}; }}", f".mean {{ stroke: {c['ink']}; }}",
             f".dot {{ stroke: {c['surface']}; }}", f".open {{ fill: {c['surface']}; }}"]
    for name, key in (("s1", "s1"), ("s2", "s2"), ("neutral", "ink2")):
        rules += [f".line.{name}, .open.{name} {{ stroke: {c[key]}; }}",
                  f".band.{name}, .bar.{name}, .dot.{name} {{ fill: {c[key]}; }}"]
    return "\n".join(rules)


STYLE = f"{BASE}{_colours(LIGHT)}\n@media (prefers-color-scheme: dark) {{\n{_colours(DARK)}\n}}\n"


def num(v: float) -> str:
    """A coordinate with at most two decimals, so output is stable and small."""
    if not math.isfinite(v):
        raise ValueError(f"cannot draw a non-finite coordinate: {v}")
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def tick_label(v: float) -> str:
    """A tick value: whole numbers with thousands separators, otherwise up to two decimals."""
    if abs(v - round(v)) < 1e-9:
        return f"{round(v):,}"
    return f"{v:.2f}".rstrip("0").rstrip(".")


def text_width(s: str, size: float) -> float:
    return len(s) * size * CHAR_WIDTH


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h


@dataclass(frozen=True)
class Scale:
    """Maps data values in [lo, hi] onto pixels from start to end, linearly or on a log scale."""
    lo: float
    hi: float
    start: float
    end: float
    log: bool = False

    def __post_init__(self) -> None:
        if not self.hi > self.lo:
            raise ValueError(f"empty domain [{self.lo}, {self.hi}]")
        if self.log and self.lo <= 0:
            raise ValueError("a log scale needs a positive domain")

    def __call__(self, v: float) -> float:
        if self.log:
            f = (math.log(v) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        else:
            f = (v - self.lo) / (self.hi - self.lo)
        return self.start + f * (self.end - self.start)


def nice_ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    """Round tick values (1, 2 or 5 times a power of ten apart) from at or below lo to at or above hi."""
    if not hi > lo:
        raise ValueError(f"empty range [{lo}, {hi}]")
    raw = (hi - lo) / target
    mag = 10.0 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw * (1 - 1e-12))
    first = math.floor(lo / step + 1e-9) * step
    count = math.ceil((hi - first) / step - 1e-9)
    return [round(first + i * step, 10) for i in range(count + 1)]


def text(x: float, y: float, s: str, cls: str = "label", anchor: str = "start") -> str:
    return f'<text x="{num(x)}" y="{num(y)}" class="{cls}" text-anchor="{anchor}">{escape(s)}</text>'


def rule(x1: float, y1: float, x2: float, y2: float, cls: str) -> str:
    return f'<line x1="{num(x1)}" y1="{num(y1)}" x2="{num(x2)}" y2="{num(y2)}" class="{cls}"/>'


def _d(points: Sequence[Point]) -> str:
    return "M" + " L".join(f"{num(x)} {num(y)}" for x, y in points)


def polyline(points: Sequence[Point], cls: str) -> str:
    return f'<path d="{_d(points)}" class="{cls}"/>' if len(points) > 1 else ""


def steps_after(points: Sequence[Point]) -> list[Point]:
    """The corners of a step function that holds each value until the next point."""
    out: list[Point] = []
    for i, (x, y) in enumerate(points):
        if i:
            out.append((x, out[-1][1]))
        out.append((x, y))
    return out


def band(upper: Sequence[Point], lower: Sequence[Point], cls: str) -> str:
    if len(upper) < 2:
        return ""
    return f'<path d="{_d(list(upper) + list(reversed(lower)))} Z" class="{cls}"/>'


def marker(x: float, y: float, cls: str, shape: str = "circle", tip: str | None = None) -> str:
    r = DOT_R
    if shape == "circle":
        mark = f'<circle cx="{num(x)}" cy="{num(y)}" r="{num(r)}" class="{cls}"/>'
    elif shape == "square":
        mark = f'<rect x="{num(x - r)}" y="{num(y - r)}" width="{num(2 * r)}" height="{num(2 * r)}" class="{cls}"/>'
    elif shape == "triangle":
        h = r * 1.15
        mark = f'<path d="{_d([(x, y - h), (x + h, y + h * 0.8), (x - h, y + h * 0.8)])} Z" class="{cls}"/>'
    else:
        raise ValueError(f"unknown marker shape {shape!r}")
    return f"<g><title>{escape(tip)}</title>{mark}</g>" if tip else mark


def clipped(box: Box, clip_id: str, marks: Sequence[str]) -> list[str]:
    """Marks drawn only inside box, so a band or line past the axis range cannot spill over the chart."""
    return [f'<clipPath id="{clip_id}"><rect x="{num(box.x)}" y="{num(box.y)}" width="{num(box.w)}" '
            f'height="{num(box.h)}"/></clipPath>', f'<g clip-path="url(#{clip_id})">', *marks, "</g>"]


def x_axis(box: Box, scale: Scale, ticks: Sequence[float], title: str, grid: bool = False,
           fmt: Callable[[float], str] = tick_label) -> list[str]:
    out = [rule(box.x, box.bottom, box.right, box.bottom, "axis")]
    for t in ticks:
        x = scale(t)
        if grid:
            out.append(rule(x, box.y, x, box.bottom, "grid"))
        out.append(text(x, box.bottom + 15, fmt(t), "tick", "middle"))
    out.append(text(box.x + box.w / 2, box.bottom + 33, title, "note", "middle"))
    return out


def y_axis(box: Box, scale: Scale, ticks: Sequence[float], title: str | None,
           fmt: Callable[[float], str] = tick_label) -> list[str]:
    out = []
    for t in ticks:
        y = scale(t)
        out.append(rule(box.x, y, box.right, y, "grid"))
        out.append(text(box.x - 6, y + 4, fmt(t), "tick", "end"))
    if title:
        out.append(text(box.x, box.y - 10, title, "note"))
    return out


def legend(x: float, y: float, items: Sequence[tuple[str, str, str]]) -> list[str]:
    """One row of keys. Each item is (label, series class, key) with key "line", "band" or a marker shape;
    a key of "none" prints the label alone."""
    out, at = [], x
    for label, cls, key in items:
        if key == "line":
            out.append(rule(at, y - 4, at + 18, y - 4, f"line {cls}"))
            at += 24
        elif key != "none":
            out.append(marker(at + 5, y - 4, f"dot {cls}", key))
            at += 16
        out.append(text(at, y, label, "label"))
        at += text_width(label, 12) + 22
    return out


def document(width: float, height: float, title: str, subtitle: str, desc: str, body: Sequence[str]) -> str:
    """The whole SVG: theme, background, title and subtitle at the top left, then the body."""
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{num(width)}" height="{num(height)}" '
            f'viewBox="0 0 {num(width)} {num(height)}" role="img" aria-labelledby="title desc">\n'
            f'<title id="title">{escape(title)}</title>\n<desc id="desc">{escape(desc)}</desc>\n'
            f"<style>{STYLE}</style>\n"
            f'<rect class="bg" width="{num(width)}" height="{num(height)}"/>\n')
    top = [text(24, 30, title, "title"), text(24, 50, subtitle, "sub")] if subtitle else [text(24, 30, title, "title")]
    return head + "\n".join([*top, *(b for b in body if b)]) + "\n</svg>\n"

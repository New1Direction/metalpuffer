"""Package power on Apple silicon, from powermetrics' text output (BENCHMARK_PLAN.md section 8).

The owner runs the capture with sudo for the length of a Metal session; command() gives the command. Reading it
needs no privileges. Each sample reports the average power over its own interval, so the energy over a window is
the sum, over samples, of power times the sample's overlap with the window.

Times: a sample's header gives the wall time to the whole second, and its interval to 10 microseconds. So the
sample boundaries are the cumulative intervals plus one offset. The offset is fixed by the whole-second stamps:
it must put every sample's end inside its stamped second. Over many samples the rollovers pin it to a fraction of
an interval, and info["offset_uncertainty_s"] says how closely. If the stamps conflict (the clock stepped), the
median is used instead, and info["fallback"] says so.

Scope and accuracy: the figures come from Apple's energy model. Its manual says they are estimates that may be
inaccurate and must not be used to compare devices, so they are reported with that label and never compared with
nvidia-smi's board power.
"""

from __future__ import annotations

import math
import re
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from itertools import accumulate
from pathlib import Path

SCOPE = "CPU + GPU + ANE package power, estimated by powermetrics"
HEADER = re.compile(r"^\*\*\* Sampled system activity \((.+?)\) \(([\d.]+)ms elapsed\) \*\*\*$")
POWER = {"cpu_w": re.compile(r"^CPU Power: ([\d.]+) mW$"),
         "gpu_w": re.compile(r"^GPU Power: ([\d.]+) mW$"),
         "ane_w": re.compile(r"^ANE Power: ([\d.]+) mW$"),
         "combined_w": re.compile(r"^Combined Power \(CPU \+ GPU \+ ANE\): ([\d.]+) mW$")}
STAMP_FORMAT = "%a %b %d %H:%M:%S %Y %z"
CHUNK = 600  # samples per offset fit: a minute at 100 ms, with a stamp rollover every 10 samples
MAX_CROSSING_S = 0.2  # bounds crossed by more than this mean the clock stepped, not drift


@dataclass(frozen=True)
class Sample:
    start: float  # seconds since the epoch
    end: float
    cpu_w: float | None
    gpu_w: float | None
    ane_w: float | None
    combined_w: float | None


def command(out: Path, interval_ms: int = 250) -> list[str]:
    """The capture, run by the owner: CPU and GPU samplers, power averages off (-a 0), written to out."""
    return ["sudo", "powermetrics", "--samplers", "cpu_power,gpu_power", "-i", str(interval_ms), "-a", "0",
            "-o", str(out)]


def _fields(sample: dict) -> set[str]:
    return {k for k in POWER if sample[k] is not None}


def parse_lines(lines: Iterable[str]) -> list[dict]:
    """Every sample block: its whole-second stamp, its interval and its powers in W (the first value of each kind,
    from the processor section). A block with no power, or the last block if it lacks fields the first one has
    (cut off at the end of the file), is dropped. Other blocks, such as power averages, are not samples."""
    blocks: list[dict] = []
    current: dict | None = None
    for raw in lines:
        line = raw.strip()
        header = HEADER.match(line)
        if header or line.startswith("*** "):
            current = None
            if header:
                stamp = datetime.strptime(header.group(1), STAMP_FORMAT).timestamp()
                current = {"stamp": int(stamp), "elapsed_s": float(header.group(2)) / 1000.0, **dict.fromkeys(POWER)}
                blocks.append(current)
            continue
        if current is not None:
            for key, pattern in POWER.items():
                found = pattern.match(line)
                if found and current[key] is None:
                    current[key] = float(found.group(1)) / 1000.0
    blocks = [b for b in blocks if _fields(b)]
    if len(blocks) > 1 and _fields(blocks[-1]) < _fields(blocks[0]):
        blocks.pop()
    return blocks


def parse(text: str) -> list[dict]:
    return parse_lines(text.splitlines())


def _chunk_offset(blocks: list[dict], ends: list[float]) -> tuple[float, float, bool]:
    """(offset, uncertainty, fell back) for consecutive samples. The offset should put every sample's end inside
    its stamped second: the midpoint of the bounds that implies, which also minimizes the worst violation when
    drift inside the chunk makes them cross slightly. The uncertainty is half the distance between the bounds.
    Bounds crossed by more than MAX_CROSSING_S mean the clock stepped; then the median is used."""
    lower = max(b["stamp"] - c for b, c in zip(blocks, ends))
    upper = min(b["stamp"] + 1.0 - c for b, c in zip(blocks, ends))
    if lower - upper > MAX_CROSSING_S:
        return statistics.median(b["stamp"] + 0.5 - c for b, c in zip(blocks, ends)), 0.5, True
    return (lower + upper) / 2.0, abs(upper - lower) / 2.0, False


def _interpolate(knots: list[tuple[float, float]], x: float) -> float:
    """Piecewise-linear through (x, y) knots in x order, constant beyond the first and last."""
    if x <= knots[0][0]:
        return knots[0][1]
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return knots[-1][1]


def align(blocks: list[dict]) -> tuple[list[Sample], dict]:
    """The samples placed in wall time (see the module docstring). The offset is fitted per chunk of CHUNK
    samples and interpolated between chunk centres, which follows the slow drift between the printed intervals and
    the wall clock; sample k spans [boundary k - 1, boundary k], so samples stay contiguous."""
    if not blocks:
        return [], {"samples": 0, "offset_uncertainty_s": None, "fallback": False, "drift_s": None}
    ends = list(accumulate(b["elapsed_s"] for b in blocks))
    chunks = [range(i, min(i + CHUNK, len(blocks))) for i in range(0, len(blocks), CHUNK)]
    fits = [(_chunk_offset([blocks[k] for k in r], [ends[k] for k in r]), statistics.fmean(ends[k] for k in r))
            for r in chunks]
    knots = [(centre, offset) for (offset, _, _), centre in fits]
    boundaries = [_interpolate(knots, c) + c for c in (0.0, *ends)]
    samples = [Sample(boundaries[k], boundaries[k + 1], b["cpu_w"], b["gpu_w"], b["ane_w"], b["combined_w"])
               for k, b in enumerate(blocks)]
    return samples, {"samples": len(samples), "offset_uncertainty_s": max(u for (_, u, _), _ in fits),
                     "fallback": any(f for (_, _, f), _ in fits), "drift_s": knots[-1][1] - knots[0][1],
                     "intervals_s": {"min": min(b["elapsed_s"] for b in blocks),
                                     "max": max(b["elapsed_s"] for b in blocks)}}


def read(path: Path) -> tuple[list[Sample], dict]:
    with path.open(errors="replace") as lines:
        return align(parse_lines(lines))


def energy(samples: list[Sample], start: float, end: float, field: str = "combined_w") -> dict:
    """Energy in J over [start, end]: None unless the capture covers the whole window with that field."""
    out = {"joules": None, "scope": SCOPE, "field": field, "samples": 0}
    if end <= start or not samples or samples[0].start > start or samples[-1].end < end:
        return out
    parts = [(getattr(s, field), min(s.end, end) - max(s.start, start)) for s in samples
             if min(s.end, end) > max(s.start, start)]
    if any(power is None for power, _ in parts):
        return out
    return {**out, "joules": math.fsum(power * overlap for power, overlap in parts), "samples": len(parts)}

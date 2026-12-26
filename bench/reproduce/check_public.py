#!/usr/bin/env python3
"""Check public wording and links, and verify the archived numbers against their raw results."""
from __future__ import annotations

import csv
import gzip
import json
import re
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
BASELINES = "bench/reproduce/BASELINES.md"
PUBLIC = ["README.md", "RELEASE.md", *sorted(str(p.relative_to(ROOT)) for p in (ROOT / "docs").glob("*.md"))]
LINKED = PUBLIC + [BASELINES, "bench/reproduce/INTEGRATION.md", "AGENTS.md", "BENCHMARK_RULES.md", "bench/NEXT.md", "bench/THROUGHPUT.md", "bench/DEMOS.md",
                   "bench/ENGINE_CHECKS.md", "bench/RESULTS.md", "bench/BREAKOUT_UNDER_1S.md",
                   "bench/reproduce/README.md", "bench/reproduce/PLAN.md", "bench/transfer/README.md",
                   "bench/breakout_final/README.md",
                   "bench/cpu_breakout/README.md", "bench/cpu_breakout/PLAN.md"]
HYPE = re.compile(r"\b(fastest|record-breaking|world record|beats?|blazing|ultra-high|unmatched|state-of-the-art)\b", re.I)
SPEED = re.compile(r"\d[\d.,]*\s?[MKB]?\s?(?:SPS|steps/s|steps per second)", re.I)
README_WORDS = 800


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def prose(text):
    """Drop code, where commands and operators may use any character."""
    return re.sub(r"`[^`\n]*`", "", re.sub(r"```.*?```", "", text, flags=re.S))


def anchors(text):
    """The heading links GitHub generates."""
    found = set()
    for title in re.findall(r"^#{1,6} (.+)$", re.sub(r"```.*?```", "", text, flags=re.S), flags=re.M):
        title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title).lower()
        slug = re.sub(r"[^\w\- ]", "", title).strip().replace(" ", "-")
        n, unique = 0, slug
        while unique in found:
            n += 1
            unique = f"{slug}-{n}"
        found.add(unique)
    return found


def broken_links(name):
    text = re.sub(r"```.*?```", "", read(name), flags=re.S)
    for target in re.findall(r"\]\(([^)\s]+)\)|<img src=\"([^\"]+)\"", text):
        target = target[0] or target[1]
        if re.match(r"[a-z]+:", target):
            continue
        path, _, anchor = target.partition("#")
        file = ((ROOT / name).parent / path).resolve() if path else ROOT / name
        if not file.exists():
            yield f"{name}: {target} does not exist"
        elif anchor and file.suffix == ".md" and anchor not in anchors(file.read_text(encoding="utf-8")):
            yield f"{name}: {target} has no such heading"


def wording(name):
    text = prose(read(name))
    for match in HYPE.finditer(text):
        yield f"{name}: '{match.group()}' needs a matched comparison"
    if re.search(r"!(?!\[)", text):
        yield f"{name}: exclamation mark"
    if name in ("README.md", "RELEASE.md") or name.startswith("docs/"):
        for match in SPEED.finditer(text):
            yield f"{name}: speed '{match.group()}' belongs in bench/"
    if name in ("README.md", "RELEASE.md"):
        # Leave measured rates, score percentages and timing tables in the studies
        # until a release run and independent review qualify them for publication.
        for value in re.findall(r"\b[\d,.]+\s*(?:%|(?:ms|s|seconds?|million decisions per second)\b)", text, re.I):
            yield f"{name}: measured figure {value!r} needs release evidence"
    for paragraph in re.split(r"\n\s*\n|\n- ", text):
        if re.search(r"--dist-|several macs|thunderbolt|machines", paragraph, re.I) and name == "docs/features.md":
            if "loopback" not in paragraph:
                yield f"{name}: multi-Mac text without the loopback note"


def breakout_numbers():
    with (ROOT / "bench/learning/heldout.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == "axis_pairs" and r["arm"] == "p3v2"]
    trained = [float(r["process_s"]) for r in rows]
    scored = [float(r["startup_to_verified_s"]) for r in rows]
    points = [float(r["raw_score"]) for r in rows]
    with (ROOT / "bench/learning/first_launch/observations.csv").open() as f:
        first = [float(r["total"]) for r in csv.DictReader(f) if r["probe"] == "False" and r["launch"] == "first"]
    return dict(runs=len(rows), reached=sum(p >= 700 for p in points), mean=mean(points), lowest=min(points),
                trained=(median(trained), max(trained)), scored=(median(scored), max(scored)),
                first=(median(first), max(first), len(first)))


def all_breakout_scores():
    """Mean score of every recorded seed of the published recipe that wasn't used for tuning."""
    sources = [("bench/learning/heldout.csv", "raw_score", lambda r: r["arm"] == "p3v2"),
               ("bench/learning/first_launch/observations.csv", "score", lambda r: True),
               ("bench/verification/evidence/launches.csv", "raw_score", lambda r: True),
               ("bench/verification/evidence/pairs.csv", "raw_score", lambda r: True)]
    scores = {}
    for name, column, wanted in sources:
        with (ROOT / name).open() as f:
            for r in filter(wanted, csv.DictReader(f)):
                score = float(r[column])
                # A seed that was run again must have trained the same policy.
                if abs(scores.setdefault(int(r["seed"]), score) - score) > 0.001:
                    raise ValueError(f"seed {r['seed']} has two scores")
    return list(scores.values())


def fourrooms_numbers():
    with gzip.open(ROOT / "bench/learners/raw/capacity/fourrooms.jsonl.gz", "rt") as f:
        runs = [r for r in map(json.loads, f) if r["event"] == "run"
                and r["spec"]["count"] == 2048 and r["spec"]["mode"] == "train"]
    last = [r["rows"][-1] for r in runs]
    with gzip.open(ROOT / "bench/learners/raw/confirm/fourrooms.jsonl.gz", "rt") as f:
        initial = next(r for r in map(json.loads, f) if r.get("arm") == "initial")
    return dict(rate=median(r["sps"] for r in last), seconds=median(r["process_s"] for r in runs),
                success=mean(r["success"] for r in last), untrained=initial["rows"][-1]["success"])


def expected():
    """Earlier Breakout and FourRooms measurements rebuilt from the raw files."""
    b, r, scores = breakout_numbers(), fourrooms_numbers(), all_breakout_scores()
    return [
        f"| Launch to trained policy | {b['trained'][0]:.2f} s | {b['trained'][1]:.2f} s |",
        f"| Launch to trained and scored policy | {b['scored'][0]:.2f} s | {b['scored'][1]:.2f} s |",
        f"through scoring ({b['first'][2]} builds) | {b['first'][0]:.2f} s | {b['first'][1]:.2f} s |",
        f"All {b['reached']} of these policies averaged at least 700 points, our own target.",
        f"**{sum(s >= 700 for s in scores)} of {len(scores)} reached it.** The mean was {mean(scores):.0f} "
        f"and the lowest was {min(scores):.0f}.",
        f"for one million decisions each in {r['seconds']:.0f} seconds, about {r['rate'] / 1e6:.0f} million decisions per second.",
        f"They won {r['success']:.1%} of their final games, against {r['untrained']:.1%} before training.",
    ]


def main():
    problems = [p for name in LINKED for p in broken_links(name)]
    problems += [p for name in PUBLIC for p in wording(name)]
    readme = read("README.md")
    flat = " ".join(read(BASELINES).split())
    problems += [f"{BASELINES}: raw results say '{text}'" for text in expected() if text not in flat]
    words = len(prose(readme).split())
    if words > README_WORDS:
        problems.append(f"README.md: {words} words, over the {README_WORDS} limit")
    if problems:
        sys.exit("\n".join(problems))
    print(f"OK. {len(LINKED)} pages have working links, {len(PUBLIC)} public pages follow the wording rules, "
          f"and {len(expected())} historical claims match the raw files.")


if __name__ == "__main__":
    main()

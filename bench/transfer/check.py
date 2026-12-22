#!/usr/bin/env python3
"""Rebuild the tables in this folder's README from runs.csv."""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DRAWS = 5000
GAMES = [("squared", "Squared (built-in)"), ("duel", "Duel Arena"), ("grid", "PufferLib's Squared"),
         ("snake", "Snake"), ("mass", "PointMass")]


def interval(changes):
    """95% bootstrap interval over seeds."""
    rng = random.Random(1)
    means = sorted(mean(rng.choices(changes, k=len(changes))) for _ in range(DRAWS))
    return means[int(DRAWS * 0.025)], means[int(DRAWS * 0.975)]


def signed(value):
    text = f"{value:+.2f}"
    return "0.00" if text in ("+0.00", "-0.00") else text


def load():
    runs = defaultdict(dict)
    with (HERE / "runs.csv").open() as f:
        for r in csv.DictReader(f):
            assert r["complete"] == "True"
            runs[r["family"], r["game"], r["label"]][r["seed"]] = float(r["eval_return"])
    return runs


def row(name, before, after):
    seeds = sorted(before)
    assert seeds == sorted(after) and len(seeds) == 24
    changes = [after[s] - before[s] for s in seeds]
    low, high = interval(changes)
    return (f"| {name} | {mean(before.values()):.2f} | {mean(after.values()):.2f} "
            f"| {signed(mean(changes))} | {signed(low)} to {signed(high)} |")


def tables():
    runs = load()
    gains = [row(name, runs["gains", g, "unit"], runs["gains", g, "group"])
             for g, name in GAMES if ("gains", g, "unit") in runs]
    decay = [row(name, runs["schedule", g, "762x2"], runs["schedule", g, "419x2"]) for g, name in GAMES]
    updates = [row(name, runs["schedule", g, "419x2"], runs["schedule", g, "419x4"]) for g, name in GAMES]
    return gains, decay, updates


if __name__ == "__main__":
    page = (HERE / "README.md").read_text(encoding="utf-8")
    missing = [line for table in tables() for line in table if line not in page]
    if missing:
        raise SystemExit("README.md differs from runs.csv. Expected:\n" + "\n".join(missing))
    print("OK. Every row matches runs.csv.")

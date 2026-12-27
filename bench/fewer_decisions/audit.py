#!/usr/bin/env python3
"""Recompute both FourRooms decisions from stored rows on a CPU. Requires NumPy."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"substrate"))
import confirm

RESULTS = HERE/"results"
STUDIES = (("locked", "400k-new-recipe-against-1m", 3_760_050_001),
           ("fourrooms-400k-vs-1m-3780000001", "fourrooms-400k-vs-1m-3780000001", 3_780_000_001))


def require(test, message):
    if not test:
        raise ValueError(message)


def audit(file, study, first):
    report = json.loads((RESULTS/f"{file}.json").read_text())
    scores = RESULTS/f"{study}.csv.gz"
    require(report["study"] == study and report.get("first_seed", first) == first, "wrong study")
    require(hashlib.sha256(scores.read_bytes()).hexdigest() == report["policies_sha256"], "wrong data digest")
    with gzip.open(scores, "rt") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 20_000, "wrong number of rows")
    arms = []
    for name, steps in (("control", 1_000_000), ("shorter", 400_000)):
        raw = [r for r in rows if r["arm"] == name]
        require(len({r["weights"] for r in raw}) == 10_000, f"{name} repeated weights")
        require(all(int(r["decisions"]) == steps for r in raw), f"{name} changed budget")
        arm = [dict(seed=int(r["seed"]), wins=int(r["wins"]), mean_return=float(r["mean_return"])) for r in raw]
        require([r["seed"] for r in arm] == list(range(first, first+10_000)), f"{name} incomplete seeds")
        wins = [r["wins"] for r in arm]
        require(all(0 <= n <= 100 for n in wins), f"{name} invalid game count")
        result = report[name]
        require(result["policies_at_95"] == confirm.strict(arm), f"{name} gate count")
        require(result["lowest_wins"] == min(wins), f"{name} minimum")
        require(result["under_50"] == sum(n < 50 for n in wins), f"{name} low scores")
        require(math.isclose(result["won_percent"], sum(wins)/10_000), f"{name} win rate")
        require(math.isclose(result["mean_return"], sum(r["mean_return"] for r in arm)/10_000), f"{name} return")
        arms.append(arm)
    replay = report["farama"]
    require(replay["games"] == 100*replay["confirmed"] and not replay["problems"], "incomplete replay record")
    problems, ranges = confirm.judge(*arms, replay["confirmed"])
    require(report["passed"] == (not problems) and report["problems"] == problems, "different verdict")
    for metric, endpoints in ranges.items():
        stored = report["ranges"][metric]
        require(len(stored) == 2 and all(math.isclose(x, y, abs_tol=1e-10) for x, y in zip(stored, endpoints)),
                f"{metric} interval")
    print(f"{study}: 20,000 rows agree with the summary and paired decision")


if __name__ == "__main__":
    for args in STUDIES:
        audit(*args)

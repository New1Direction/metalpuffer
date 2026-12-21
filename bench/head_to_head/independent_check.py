#!/usr/bin/env python3
"""Independent arithmetic audit of the archived M4 outcomes, Python 3.10+.

No project imports. Start with the lane-level data, raw monotonic event times
and the frozen cohort. Compare with the published summary only after computing
estimates. Does not establish that the training, physics or sensors are valid.
"""

import csv
from fractions import Fraction
import gzip
import io
import json
import math
from pathlib import Path
import random
from statistics import median, NormalDist
from zipfile import ZipFile

BASE = Path(__file__).resolve().parent
BATCH = 4096 * 32
NS = 10**9


def check(cond, reason):
    if not cond:
        raise ValueError(reason)


def near(x, y):
    check(
        math.isclose(float(x), y, rel_tol=2e-14, abs_tol=1e-12),
        f"computed {x}, stored {y}",
    )


def trial(arm, seed, thermal):
    phase = "thermal" if thermal else "confirm"
    folder = BASE / "raw/metal" / phase / f"{phase}-{arm}-{seed}"
    record = json.loads((folder / "run.json").read_text())
    check(record["complete"] and not record["nonfinite"], f"incomplete {folder}")
    ceiling = 55 if arm == "H" else 100
    budgets = [ceiling] if thermal else [1, *range(5, ceiling + 1, 5)]
    active = 0
    elapsed = {}
    # Integrate the intervals in which the process is inside training.
    # A G event alone is not completion. Include the wait through C.
    for flag, iteration, stamp, *_ in record["events"]:
        if flag in ("I", "R"):
            start = stamp
        elif flag == "C":
            active += stamp - start
            elapsed[iteration * BATCH] = active
    last = (ceiling * 1_000_000 // BATCH) * BATCH
    rate = Fraction((last - 7 * BATCH) * NS, elapsed[last] - elapsed[7 * BATCH])
    points = []
    with ZipFile(folder / "evidence.zip") as files:
        for m, ck in zip(budgets, record["checkpoints"], strict=True):
            step = (m * 1_000_000 // BATCH) * BATCH
            check(step == ck["steps"] and ck["seed"] == seed + 7000000, "checkpoint")
            data = gzip.decompress(files.read(f"{step}.csv.gz")).decode()
            rows = list(csv.DictReader(io.StringIO(data)))
            n = 1024 if m == ceiling else 128
            check(
                sorted(int(r["env"]) for r in rows) == list(range(n)),
                "unexpected evaluation lanes",
            )
            score = Fraction(sum(int(r["score"]) for r in rows), n)
            check(score == ck["score"], "incorrect score")
            verified = None if thermal else ck["verified_ns"] - record["launch_ns"]
            points.append((score, elapsed[step], verified, step))
    return rate, points


def km(values):
    # Count the risk set from scratch at each event. All arithmetic before
    # log-log CI inversion uses rational numbers and integer steps or ns.
    survival = Fraction(1)
    variance = Fraction(0)
    limits = dict(median=None, lo=None, hi=None)
    curve = []
    for time in sorted({t for t, hit in values if hit}):
        at_risk = sum(t >= time for t, _ in values)
        events = values.count((time, True))
        survival *= Fraction(at_risk - events, at_risk)
        curve.append((time, survival, at_risk, events))
        if survival <= Fraction(1, 2) and limits["median"] is None:
            limits["median"] = time
        if not survival:
            continue
        variance += Fraction(events, at_risk * (at_risk - events))
        h = -math.log(survival)
        width = NormalDist().inv_cdf(0.975) * math.sqrt(variance) / h
        for k, offset in (("lo", width), ("hi", -width)):
            if limits[k] is None and math.log(h) + offset >= math.log(math.log(2)):
                limits[k] = time
    return limits, curve


def check_threshold(records, threshold, expected):
    first = []
    for _, points in records:
        hit = next((p for p in points if p[0] >= threshold), None)
        first.append((hit or points[-1], hit is not None))
    for index, key in enumerate(("train_s", "verified_s", "steps"), start=1):
        size = 1 if key == "steps" else NS
        ref = expected[key]
        check(sum(hit for _, hit in first) == ref["success"]["k"], "success count")
        limits, curve = km([(p[index], hit) for p, hit in first])
        for (t, p, count, hits), (x, y, n, d) in zip(
            curve, ref["survival"], strict=True
        ):
            check(t == round(size * x) and (count, hits) == (n, d), "KM risk set")
            near(p, y)
        for label, t in limits.items():
            observed = ref["km"][label]
            check(
                t == (None if observed is None else round(observed * size)), "KM limits"
            )


def check_final_ci(scores, expected):
    # Endpoints are interpolated at index (B-1)q, with integer point sums.
    rng = random.Random(202612203)
    sums = [int(s * 1024) for s in scores]
    totals = sorted(sum(rng.choice(sums) for _ in range(30)) for _ in range(20000))
    for q, end in zip((1, 39), expected, strict=True):
        i, rem = divmod(q * 19999, 40)
        total = (40 - rem) * totals[i] + rem * totals[i + 1]
        near(Fraction(total, 40 * 30 * 1024), end)


def main():
    measured = {
        (arm, phase): [trial(arm, seed, phase == "thermal") for seed in seeds]
        for arm in "ABH"
        for phase, seeds in (
            ("confirm", range(241031, 241061)),
            ("thermal", range(242001, 242011)),
        )
    }
    report = json.loads((BASE / "derived/summary.json").read_text())["metal"]
    for (arm, phase), values in measured.items():
        ref = report[phase][arm]
        scores = [points[-1][0] for _, points in values]
        check(scores == ref["final_scores"], "final scores")
        near(sum(scores) / len(scores), ref["metrics"]["final_score"]["mean"])
        near(median(r for r, _ in values), ref["metrics"]["steady_sps"]["median"])
        if phase == "thermal":
            continue
        check_final_ci(scores, ref["metrics"]["final_score"]["mean_ci"])
        for points, row in zip(
            zip(*(v[1] for v in values), strict=True), ref["curve"], strict=True
        ):
            near(sum(p[0] for p in points) / 30, row["score"]["mean"])
            near(median(p[1] for p in points) / NS, row["train_s"])
            near(median(p[2] for p in points) / NS, row["verified_s"])
            check(all(p[3] == row["steps"] for p in points), "decision count")
        for k in (100, 300, 500, 700, 800):
            check_threshold(values, k, ref["thresholds"][str(k)])
    print("PASS independent M4 estimates, 120 runs and 45 survival curves")


if __name__ == "__main__":
    main()

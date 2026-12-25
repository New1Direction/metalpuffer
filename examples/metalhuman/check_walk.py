"""Deterministic assessment. Only a full Metal and MuJoCo run can pass."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median
import subprocess

SEEDS = (104729, 130363, 155921, 181081, 206369)
COUNT = 20
REASONS = ("ok", "height", "tilt", "nonfoot", "invalid")


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def classify(row):
    if not all(math.isfinite(v) for v in row.values()):
        return "invalid"
    if row["failure"] != 0:
        return REASONS[int(row["failure"])]
    if row["ticks"] != 1000 or row["min_z"] < 0.60 or row["min_up"] < math.cos(math.pi/4):
        return "incomplete"
    if row["x"] < 8 or min(row[f"q{i}"] for i in range(1, 5)) < 1.2:
        return "progress"
    if row["landings"] < 20 or min(row["left"], row["right"]) < 10:
        return "landings"
    if row["support"] < 900:
        return "support"
    return "walk"


def read_output(text, seeds, n):
    records = []
    for row in csv.DictReader(io.StringIO(text)):
        r = {k: float(v) for k, v in row.items()}
        if r["left"] + r["right"] != r["landings"] or abs(r["left"] - r["right"]) > 1:
            raise ValueError("inconsistent alternating landing counts")
        r["outcome"] = classify(r)
        records.append(r)
    if [(r["seed"], r["trial"]) for r in records] != [(s, i) for s in seeds for i in range(n)]:
        raise ValueError("missing, duplicate or out-of-order trials")
    return records


def summary(rows):
    counts = {}
    for r in rows:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    return dict(n=len(rows), survived=sum(r["ticks"] == 1000 and r["failure"] == 0 for r in rows),
                walks=counts.get("walk", 0), outcomes=counts,
                median_s=median(r["ticks"] for r in rows)/50,
                median_m=median(r["x"] for r in rows),
                median_lateral_m=median(abs(r["y"]) for r in rows),
                median_landings=median(r["landings"] for r in rows),
                median_support=median(r["support"] for r in rows)/1000)


def assess(backend, policy, seeds, n, trace=None):
    flags = ["--trace", str(trace)] if trace else []
    proc = subprocess.run(["./build/assess", *flags, backend, str(policy), str(n), *map(str, seeds)],
                          text=True, stdout=subprocess.PIPE, check=True)
    records = read_output(proc.stdout, seeds, n)
    return records, proc.stdout


def describe(name, result):
    print(f"{name:<18} up {result['survived']:3}/{result['n']}  walk {result['walks']:3}/{result['n']}  "
          f"median {result['median_s']:.2f} s  {result['median_m']:.2f} m  "
          f"{result['median_landings']:.1f} steps  {result['median_support']:.1%} support  "
          f"{result['outcomes']}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("policy", nargs="?", type=Path, default=Path("results/walk.mpw"))
    p.add_argument("--dev", choices=["cpu", "mujoco", "metal"],
                   help="separate development seeds, no gate decision")
    args = p.parse_args()
    if args.dev:
        records, _ = assess(args.dev, args.policy, [8801], 20)
        describe(f"dev {args.dev}", summary(records))
        return

    import mujoco as mj
    if mj.mj_versionString() != "4.2.0":
        raise RuntimeError("use requirements.txt for the pinned reference")
    report = dict(sha256=digest(args.policy), mujoco_version=mj.mj_versionString(),
                  seeds=SEEDS, count=COUNT, passed=True)
    if args.policy.resolve() == Path("results/walk.mpw").resolve():
        expected = Path("results/walk.sha256").read_text().split()[0]
        if report["sha256"] != expected:
            raise ValueError("committed actor differs from the frozen digest")
    print("Frozen actor SHA-256", report["sha256"], flush=True)
    for backend in ("metal", "mujoco"):
        records, raw = assess(backend, args.policy, SEEDS, COUNT, f"build/stride-{backend}.csv")
        if digest(args.policy) != report["sha256"]:
            raise RuntimeError("actor changed between runs")
        Path(f"build/walk-{backend}.csv").write_text(raw)
        groups = {seed: summary([r for r in records if r["seed"] == seed]) for seed in SEEDS}
        for seed, group in groups.items():
            describe(f"{backend} {seed}", group)
            report["passed"] &= group["walks"] >= 18
        total = summary(records)
        describe(backend, total)
        report[backend] = dict(groups=groups, total=total)
    Path("build/walk.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("STAGE 2", "PASS" if report["passed"] else "FAIL")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()

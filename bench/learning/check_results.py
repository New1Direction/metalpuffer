#!/usr/bin/env python3
"""Summarize the small public tables and optionally reconcile the archived study."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

from run_one import ROOT, command, require

HERE = Path(__file__).resolve().parent
ENGINE = "2f416582bbbc2fb97e7577a619ef599a8506b1ba"
TIP = "1152c7c2b2dc8c345a9c324f2cfcad61ee863277"


def describe(label, values, timing, score):
    seconds = [float(row[timing]) for row in values]
    points = [float(row[score]) for row in values]
    print(
        f"{label:<23} n={len(values):2} median={median(seconds):.3f} max={max(seconds):.3f} "
        f"<1s={sum(x < 1 for x in seconds):2} score={mean(points):.2f} min={min(points):.2f}"
    )


def validate(data, fresh):
    require(len(data) == 70, "wrong number of launches")
    for phase, size in (("axis_pairs", 60), ("axis_consecutive", 10)):
        launches = [r for r in data if r["phase"] == phase]
        require([int(r["sequence"]) for r in launches] == list(range(1, size + 1)), "launch order")
        if phase == "axis_pairs":
            require(
                all(
                    a["seed"] == b["seed"] and a["arm"] != b["arm"]
                    for a, b in zip(launches[::2], launches[1::2])
                ),
                "unpaired launches",
            )
    for r in data:
        expected = 172 if r["arm"] == "p3v2" else 213
        require(
            r["complete"] == "1"
            and r["nonfinite"] == "0"
            and int(r["budget_steps"]) == 16384 * expected
            and int(r["updates"]) == 4 * expected
            and int(r["eval_seed"]) == 7000000 + int(r["seed"])
            and r["episodes"] == "1024"
            and 0 <= int(r["truncated"]) <= 1024
            and float(r["evaluation_s"]) > 0
            and float(r["native_log_s"]) > 0
            and r["id"] == f"{r['phase']}-{r['arm']}-{r['seed']}"
            and r["archive"] == f"raw/{r['phase']}/{r['id']}.zip"
            and 0 <= float(r["raw_score"]) <= 864
            and float(r["native_log_s"]) < float(r["process_s"])
            and math.isclose(
                float(r["process_s"]) + float(r["evaluation_s"]),
                float(r["startup_to_verified_s"]),
                abs_tol=1e-9,
            ),
            "invalid launch",
        )
    for phase, arm, label, seeds in (
        ("axis_pairs", "p3v2", "short, paired", range(263201, 263231)),
        ("axis_pairs", "prior", "control, paired", range(263201, 263231)),
        ("axis_consecutive", "p3v2", "short, consecutive", range(263301, 263311)),
    ):
        rows = [r for r in data if r["phase"] == phase and r["arm"] == arm]
        require(sorted(int(r["seed"]) for r in rows) == list(seeds), "missing or repeated seed")
        if arm == "p3v2":
            require(
                all(
                    float(r["startup_to_verified_s"]) < 1 and float(r["raw_score"]) >= 700 for r in rows
                ),
                "published endpoint",
            )
        describe(label, rows, "startup_to_verified_s", "raw_score")
    require(len(fresh) == 26, "build diagnostic coverage")
    for a, b in zip(fresh[::2], fresh[1::2]):
        require(
            a["seed"] == b["seed"]
            and a["probe"] == b["probe"]
            and a["launch"] == "first"
            and b["launch"] == "second"
            and a["score"] == b["score"],
            "mismatched build pair",
        )
    for r in fresh:
        require(
            int(r["steps"]) == 2818048
            and 0 <= float(r["score"]) <= 864
            and 0 < float(r["engine"]) < float(r["trainer"]) < float(r["total"])
            and math.isclose(
                float(r["trainer"]) + float(r["verification"]), float(r["total"]), abs_tol=1e-9
            ),
            "invalid build clocks",
        )
    for probe, seeds in (("False", range(264001, 264011)), ("True", range(264101, 264104))):
        for which in ("first", "second"):
            rows = [r for r in fresh if r["probe"] == probe and r["launch"] == which]
            require(sorted(int(r["seed"]) for r in rows) == list(seeds), "missing build or probe")
            require(
                all(
                    r["same_ck"] == r["same_net.mpw"] == r["same_episodes.csv.gz"] == "1" for r in rows
                ),
                "repeated workloads differ",
            )
            describe(
                ("instrumented " if probe == "True" else "clean build ") + which, rows, "total", "score"
            )


def reconcile(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root)

    require(
        git("rev-parse", "HEAD").decode().strip() == TIP and not git("status", "--porcelain"),
        "use a clean, restored study checkout",
    )
    inputs = [
        "Makefile",
        "src",
        "shaders",
        "envs",
        "runtime",
        "examples",
        "bench/head_to_head",
        "bench/cross-platform",
    ]
    original = git("ls-tree", "-rz", TIP, "--", *inputs)
    release = subprocess.check_output(["git", "ls-tree", "-rz", ENGINE, "--", *inputs], cwd=ROOT)
    require(original and original == release, "released engine or reference differs from the study")
    src = root / "bench/learning"
    with (src / "derived/efficiency.csv").open() as full:
        saved = [
            line
            for i, line in enumerate(full)
            if not i or line.startswith(("axis_pairs,", "axis_consecutive,"))
        ]
    require("".join(saved) == (HERE / "heldout.csv").read_text(), "different launch tables")
    for file in ("first_launch/observations.csv", "first_launch/launch.svg", "charts/verified.svg"):
        require((src / file).read_bytes() == (HERE / file).read_bytes(), "different " + file)
    for name, phase, arm, seed in (
        ("gpu-short", "axis_pairs", "p3v2", 263201),
        ("gpu", "reliability", "short", 262101),
        ("gpu-long", "reliability", "long", 262101),
        ("hybrid", "launch", "fast", 255001),
    ):
        with ZipFile(src / f"raw/{phase}/{phase}-{arm}-{seed}.zip") as z:
            run = json.loads(z.read("run.json"))
        args, env, steps = command(name, seed, Path("$RUN"))
        expected = [v.replace(str(ROOT), "$REPO/bench/learning/build/release") for v in args]
        require(
            expected == run["command"]
            and dict(env, MP_NO_PSO_CACHE="1") == run["environment"]
            and steps == run["job"]["steps"],
            "preset drift " + name,
        )
    print("PASS pinned engine, references, tables, charts and four presets match the archived study")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, help="root of restored checkout")
    args = p.parse_args()
    with (
        (HERE / "heldout.csv").open() as src,
        (HERE / "first_launch/observations.csv").open() as builds,
    ):
        validate(list(csv.DictReader(src)), list(csv.DictReader(builds)))
    if args.study:
        reconcile(args.study.resolve())

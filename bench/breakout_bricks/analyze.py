#!/usr/bin/env python3
"""Turn one study.sh run into runs.csv, curves.csv, trainer_lines.txt and SUMMARY.md, by the rules in PLAN.md.

Usage: analyze.py OUTDIR"""
from __future__ import annotations

import csv
import gzip
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cross-platform"))

from analysis import stats  # noqa: E402

ARMS = ("base", "new", "control")
PLANNED_SEEDS = 30
CURVE_EVERY = 40  # curves.csv keeps every 40th iteration, about 10M steps
TARGET = 19.0
MIN_SPEEDUP = 1.02
MAX_SCORE_LOSS = 0.5
MAX_NOISE = 0.005
MAX_LOST_PASSES = 3
MIN_IDLE = 90.0
SPS_RE = re.compile(r"Finished breakout .*?time=([\d.]+)s \| Total SPS=(\d+).*NaNs=(\w+)")


class Run(NamedTuple):
    seed: int
    arm: str
    sps: int
    train_s: float
    s_to_target: float | None  # training clock when the trainer's own running return first reached TARGET
    score: float
    other_gpu: float  # percent of the GPU used by other programs during the run
    attempts: int     # bench.sh repeats a run when other_gpu passes 20%


def final_line(out: Path, arm: str, seed: int) -> str:
    """The trainer's own last line, or an error if the run did not finish or its numbers broke."""
    text = (out / "logs" / f"{arm}_s{seed}_C_1.out").read_text(errors="replace")
    lines = [line for line in text.splitlines() if SPS_RE.search(line)]
    if not lines:
        raise ValueError(f"{arm} seed {seed}: the trainer printed no final line")
    if "NaNs=NO" not in lines[-1]:
        raise ValueError(f"{arm} seed {seed}: the trainer reported NaNs")
    return lines[-1]


def read_log(out: Path, arm: str, seed: int) -> list[dict]:
    with gzip.open(out / "logs" / f"{arm}_s{seed}_C_1.jsonl.gz", "rt") as log:
        return [json.loads(line) for line in log]


def read_run(out: Path, arm: str, seed: int, scores: dict[str, float]) -> Run:
    """One run's numbers. A run that crashed or was not scored raises, so it cannot drop out of the counts."""
    found = SPS_RE.search(final_line(out, arm, seed))
    name = f"{arm}_s{seed}"
    if name not in scores:
        raise ValueError(f"{name}: no score")
    reached = next((row["elapsed_s"] for row in read_log(out, arm, seed) if row["ep_return"] >= TARGET), None)
    gpu = (out / "logs" / f"{name}_C_1.gpu").read_text().split()
    return Run(seed, arm, int(found.group(2)), float(found.group(1)), reached, scores[name], float(gpu[1]), int(gpu[-1]))


def read_machine(path: Path) -> list[dict[str, str]]:
    """The machine record. study.sh writes the "end" row after the last seed, so without it the study was cut short."""
    with path.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not rows or rows[-1]["seed"] != "end":
        raise ValueError(f"{path}: no end row, so the study was interrupted")
    seeds = [int(r["seed"]) for r in rows[:-1]]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"{path}: expected one row per distinct seed before the end row")
    return rows


def read_scores(path: Path, seeds: list[int]) -> dict[str, float]:
    expected = {f"{arm}_s{seed}" for seed in seeds for arm in ARMS}
    scores = {}
    with path.open() as f:
        for name, value in csv.reader(f, delimiter="\t"):
            if name in scores or name not in expected or not math.isfinite(float(value)):
                raise ValueError(f"{path}: repeated, unexpected or invalid score for {name}")
            scores[name] = float(value)
    if expected.difference(scores):
        raise ValueError(f"{path}: missing scores")
    return scores


def completeness(seeds: int) -> str:
    if seeds == PLANNED_SEEDS:
        return f"All {seeds} planned seeds ran for each build."
    return f"**NOT THE PLANNED STUDY: {seeds} seeds, and PLAN.md asks for {PLANNED_SEEDS}.**"


def paired(runs: list[Run], arm: str, field: str) -> list[tuple[float, float]]:
    """(base, arm) values of `field`, seed by seed."""
    by_key = {(r.arm, r.seed): getattr(r, field) for r in runs}
    seeds = sorted({r.seed for r in runs})
    return [(by_key["base", s], by_key[arm, s]) for s in seeds]


def mean_interval(values: list[float]) -> tuple[float, float, float]:
    low, high = stats.bootstrap_ci(values)
    return statistics.fmean(values), low, high


def verdicts(runs: list[Run]) -> dict[str, tuple[bool, str]]:
    """PLAN.md's rules, each with whether it passed and the numbers behind it."""
    speed = mean_interval([n / b for b, n in paired(runs, "new", "sps")])
    noise = mean_interval([c / b for b, c in paired(runs, "control", "sps")])
    score = mean_interval([n - b for b, n in paired(runs, "new", "score")])
    passes = {arm: sum(r.score >= TARGET for r in runs if r.arm == arm) for arm in ARMS}
    count = len(runs) // len(ARMS)
    return {
        "Speed": (speed[1] >= MIN_SPEEDUP,
                  f"new / base = {speed[0]:.4f} (95% interval {speed[1]:.4f} to {speed[2]:.4f}); needs a lower end of at least {MIN_SPEEDUP}"),
        "Noise": (noise[1] <= 1 + MAX_NOISE and noise[2] >= 1 - MAX_NOISE,
                  f"control / base = {noise[0]:.4f} (95% interval {noise[1]:.4f} to {noise[2]:.4f}); identical code"),
        "Score": (score[1] > -MAX_SCORE_LOSS,
                  f"new - base = {score[0]:+.3f} (95% interval {score[1]:+.3f} to {score[2]:+.3f}); needs a lower end above -{MAX_SCORE_LOSS}"),
        "Target": (passes["base"] - passes["new"] <= MAX_LOST_PASSES,
                   f"runs scoring at least {TARGET:g}: base {passes['base']}/{count}, new {passes['new']}/{count}, control {passes['control']}/{count}"),
    }


def machine_label(rows: list[dict[str, str]]) -> str:
    swap = max(float(r["swap_mb"]) for r in rows)
    idle = min(float(r["cpu_idle"]) for r in rows)
    paged = int(rows[-1]["swap_pages"]) - int(rows[0]["swap_pages"])
    quiet = swap == 0 and idle >= MIN_IDLE
    return (f"**{'QUIET' if quiet else 'EXPLORATORY'}.** Before each seed: swap in use at most {swap:.0f} MB, CPU at least {idle:.0f}% "
            f"idle, memory at least {min(int(r['mem_free']) for r in rows)}% free. Heat was not measured. "
            f"{paged} pages moved to or from swap during the study.")


def arm_row(runs: list[Run], arm: str) -> str:
    mine = [r for r in runs if r.arm == arm]
    sps = [r.sps / 1e6 for r in mine]
    score = [r.score for r in mine]
    times = [r.s_to_target for r in mine if r.s_to_target is not None]
    to_target = f"{statistics.median(times):.2f} s ({len(times)}/{len(mine)})" if times else f"never (0/{len(mine)})"
    return (f"| {arm} | {statistics.median(sps):.2f}M | {min(sps):.2f}M to {max(sps):.2f}M | {statistics.median(r.train_s for r in mine):.2f} s "
            f"| {statistics.fmean(score):.2f} | {min(score):.2f} | {to_target} |")


def summary(runs: list[Run], machine: list[dict[str, str]], launches: dict[str, list[float]], about: str) -> str:
    rules = verdicts(runs)
    launch = ", ".join(f"{arm} {statistics.median(v):.2f} s (slowest {max(v):.2f})" for arm, v in launches.items())
    return "\n".join([
        "# Results", "", "Made by `analyze.py` from `study.sh`. The rules were fixed in PLAN.md first.", "",
        "This is our own Mini Breakout, not PufferLib's. The numbers can't be compared with PufferLib's.", "", about, "",
        "The CPU trains part of every batch on 9 threads (the default), so these are speeds of the whole chip, not of the GPU alone.", "",
        f"| Build | Median steps/s | Slowest to fastest | Training time | Mean score | Lowest score | Training return reaches {TARGET:g} |",
        "|---|---:|---:|---:|---:|---:|---:|", *(arm_row(runs, arm) for arm in ARMS), "",
        f"{completeness(len(runs) // len(ARMS))} Runs repeated because other programs used over 20% of the GPU: "
        f"{sum(r.attempts > 1 for r in runs)}. Scores are out of 37, over 4,096 games each, played by the old build on the CPU. "
        "The last column is the median time over the runs that got there, on the training clock. It uses the trainer's own noisy "
        "running return, so small gaps between builds mean nothing.", "",
        "| Rule | Result | Numbers |", "|---|---|---|",
        *(f"| {name} | {'pass' if ok else '**FAIL**'} | {text} |" for name, (ok, text) in rules.items()), "",
        f"Launch to exit, five launches each, with start-up and a warm shader cache: {launch}.", "",
        machine_label(machine), ""])


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    machine = read_machine(out / "machine.tsv")
    seeds = [int(r["seed"]) for r in machine if r["seed"] != "end"]
    scores = read_scores(out / "scores.tsv", seeds)
    runs = [read_run(out, arm, seed, scores) for seed in seeds for arm in ARMS]
    launches: dict[str, list[float]] = {}
    for arm, seconds in csv.reader((out / "launch.tsv").open(), delimiter="\t"):
        launches = {**launches, arm: [*launches.get(arm, []), float(seconds)]}
    with (out / "runs.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(Run._fields)
        writer.writerows(runs)
    with (out / "curves.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("seed", "arm", "steps", "elapsed_s", "ep_return"))
        writer.writerows((r.seed, r.arm, row["steps"], row["elapsed_s"], row["ep_return"])
                         for r in runs for row in read_log(out, r.arm, r.seed)[CURVE_EVERY - 1::CURVE_EVERY])
    (out / "trainer_lines.txt").write_text("".join(f"{r.arm} {r.seed} {final_line(out, r.arm, r.seed)}\n" for r in runs))
    text = summary(runs, machine, launches, (out / "about.txt").read_text().strip())
    (out / "SUMMARY.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

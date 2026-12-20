"""Run a single predeclared block. Existing runs are never replaced."""

from __future__ import annotations

import argparse
from itertools import groupby
from pathlib import Path
import statistics
import sys
import tempfile

from common import HERE, XP, capture, dump, read, require, sha, source_check
from design import ARMS, P, schedule
from machine import artifacts, environment_gate, machine, utc
from power import Sampler
from train import resources, run_one, thermal_final

sys.path.insert(0, str(XP / "analysis"))
import stats  # noqa: E402


def crossing(r, threshold=700, clock="train_s"):
    checkpoints = r["checkpoints"]
    first = next((x for x in checkpoints if x["score"] >= threshold), None)
    if first:
        return first[clock], 1
    return (checkpoints[-1][clock] if checkpoints else 0), 0


def choose(backend, folder, overrides=None):
    inputs = {}
    scores = []
    jobs = schedule(backend, "tuning")
    for name in ARMS[backend]["candidates"]:
        trials = []
        for j in jobs:
            if j["arm"] != name:
                continue
            file = folder / "tuning" / j["id"] / "run.json"
            r = read(file)
            require(r["job"] == j, "tuning record differs from schedule")
            inputs[j["id"]] = sha(file)
            trials.append(overrides[j["id"]] if overrides is not None else r)
        times, events = zip(*(crossing(t, P["primary"]) for t in trials))
        median = stats.km_median(times, events)["median"]
        final = (
            statistics.mean(t["checkpoints"][-1]["score"] for t in trials)
            if all(t["complete"] for t in trials)
            else None
        )
        scores.append(
            dict(name=name, hits=sum(events), median=median, mean_final=final)
        )
    scores.sort(
        key=lambda s: (
            -s["hits"],
            s["median"] if s["median"] is not None else float("inf"),
            -(s["mean_final"] if s["mean_final"] is not None else -1),
            s["name"],
        )
    )
    return dict(winner=scores[0]["name"], ranking=scores, input_sha256=inputs)


def run(backend, phase, folder):
    source_check(backend)
    gate = environment_gate(backend, folder)
    winner = None
    if phase != "smoke":
        previous = {"tuning": "smoke", "confirm": "tuning", "thermal": "confirm"}[phase]
        require(
            (folder / previous / "completed.json").is_file(), "missing previous block"
        )
    if phase in ("confirm", "thermal"):
        selection = read(folder / "selection.json")
        require(selection == choose(backend, folder), "selection does not match tuning")
        winner = selection["winner"]
    jobs = schedule(backend, phase, winner)
    manifest = dict(
        jobs=jobs,
        host=machine(backend),
        commit=capture("git", "rev-parse", "HEAD"),
        gate=gate,
        artifacts=artifacts(backend),
        selection=winner,
    )
    if backend == "cuda":
        require("RTX 5090" in manifest["host"]["gpu"], "expected RTX 5090")
    base = folder / phase
    base.mkdir(exist_ok=False)
    dump(base / "plan.json", manifest)
    work = HERE / "work"
    work.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=f"{backend}-{phase}-", dir=work))
    report = {}
    thermal = phase == "thermal"
    for _, block in groupby(jobs, lambda j: j["arm"] if thermal else j["id"]):
        with Sampler(backend) as sampler:
            recs = []
            for job in block:
                print(utc(), "starting", job["id"], flush=True)
                recs.append(run_one(job, base, scratch / job["id"], validate=True))
        for r in recs:
            label = r["job"]["id"]
            if thermal:
                thermal_final(r, base, scratch / label)
            if "exit_ns" in r:
                resources(r, sampler.headers, sampler.rows, base / label)
            report[label] = dict(
                complete=r["complete"],
                inference=r.get("inference", {}).get("pass"),
                sha256=sha(base / label / "run.json"),
            )
            print(utc(), label, report[label], r.get("error", ""), flush=True)
        if len(report) >= 3 and all(
            not row["complete"] for row in list(report.values())[-3:]
        ):
            raise RuntimeError(
                "three consecutive failures, investigate harness before proceeding"
            )
    if phase == "tuning":
        require(not (folder / "selection.json").exists(), "prior selection")
        dump(folder / "selection.json", choose(backend, folder))
    dump(
        base / "completed.json",
        dict(runs=report, host=machine(backend), plan_sha256=sha(base / "plan.json")),
    )
    print(
        "scheduled",
        len(jobs),
        "complete",
        sum(row["complete"] for row in report.values()),
        "trace passes",
        sum(bool(row["inference"]) for row in report.values()),
    )
    if phase == "smoke":
        require(
            all(row["complete"] and row["inference"] for row in report.values()),
            "check smoke failures",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["cuda", "metal"])
    parser.add_argument("phase", choices=["smoke", "tuning", "confirm", "thermal"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.backend, args.phase, args.out.resolve())

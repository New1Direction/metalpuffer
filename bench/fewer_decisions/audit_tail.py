#!/usr/bin/env python3
"""Check both archived FourRooms comparisons from their rows and replay events."""
import csv
import gzip
import json
import math

import paired_tail as study
from paired_tail import require

DATA = study.HERE / "results/tail"


def audit(phase):
    folder = DATA / phase
    plan = json.loads((folder / "plan.json").read_text())
    result = json.loads((folder / "result.json").read_text())
    rules = json.loads((study.HERE / f"tail-{phase}.json").read_text())
    first, n = rules["first"], study.PHASES[phase]
    require(plan["rules"] == rules and plan["pairs"] == n and plan["first"] == first, "wrong block")
    require(result["study"] == plan["study"] == f"fourrooms-tail-{phase}-{first}", "wrong study")
    scores, events = folder / "policies.csv.gz", folder / "events.jsonl"
    require(study.runs.sha256(scores) == result["policies_sha256"], "changed rows")
    require(study.runs.sha256(events) == result["events_sha256"], "changed replay log")

    rows = {a: [] for a in study.ARMS}
    with gzip.open(scores, "rt") as f:
        for r in csv.DictReader(f):
            for key in ("seed", "wins", "decisions", "updates", "eval_steps"):
                r[key] = int(r[key])
            r["mean_return"] = float(r["mean_return"])
            steps = study.ARMS[r["arm"]]
            require(r["decisions"] == steps and r["updates"] == 2*((steps+1023)//1024), "wrong budget")
            require(0 <= r["wins"] <= 100 and math.isfinite(r["mean_return"]), "invalid score")
            rows[r["arm"]].append(r)

    # The event log records completed Farama checks. The audit does not replay games.
    verified = dict.fromkeys(rows, 0)
    for arm, policies in rows.items():
        require([r["seed"] for r in policies] == list(range(first, first+n)), "missing or repeated seed")
        require(len({r["weights"] for r in policies}) == n, "duplicate weights")
        require(plan["commands"][arm] == study.arguments(arm, first, plan["batch"]), "recipe mismatch")
    with events.open() as f:
        for event in map(json.loads, f):
            if event["kind"] != "replay-complete":
                continue
            arm, count = event["arm"], event["count"]
            start = verified[arm]
            batch = rows[arm][start:start+count]
            require(0 < count == len(batch) and event["first"] == first+start, "replay gap or overlap")
            require(event["games"] == 100*count and
                    event["decisions"] == sum(r["eval_steps"] for r in batch), "replay count")
            verified[arm] += count
    require(all(v == n for v in verified.values()), "incomplete replay")
    actual = study.judge(rows, verified, n)
    for key in ("stats", "passed", "problems"):
        require(result[key] == actual[key], f"{phase} {key} mismatch")
    for key, interval in actual["ranges"].items():
        require(all(math.isclose(x, y, rel_tol=0, abs_tol=1e-10)
                    for x, y in zip(interval, result["ranges"][key], strict=True)), "different interval")
    require(not actual["passed"], "the archived comparison failed")
    print(f"{phase}: {n:,} pairs verified. Recorded FAIL confirmed ({', '.join(actual['problems'])}).")


if __name__ == "__main__":
    for phase in study.PHASES:
        audit(phase)

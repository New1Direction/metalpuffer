"""Reconstruct a drive plan from the saved rows, without using the C++ reducer."""
import base64
import csv
import itertools
import json
import math
from pathlib import Path
import sys

if not __debug__:
    sys.exit("Run without -O for checks")
folder = Path(sys.argv[1])
report = json.loads((folder / "summary.json").read_text())
with (folder / "branches.csv").open() as stream:
    rows = list(csv.DictReader(stream))
candidates = report["candidates"]
n, m = report["responses"], report["held_out_responses"]
assert (n, m) == (25, 16)
assert len(rows) == len(candidates) * n + m
assert {0, 1} <= {p["action"] for p in candidates}
assert len(set(p["action"] for p in candidates)) == len(candidates)
assert len({r["actor"] for r in rows}) == 1
nominal = float(rows[0]["preferred_speed"])


def verify(group, start, candidate, expected):
    speeds = [-4, -2, 0, 2, 4] if not start else [-3, -1, 1, 3]
    cases = list(itertools.product(speeds, repeat=2))
    if not start:
        cases.remove((0, 0))
        cases.insert(0, (0, 0))
    assert len(group) == len(cases)
    for i, (r, (h, delta)) in enumerate(zip(group, cases)):
        assert r["phase"] == ("held_out" if start else "plan")
        assert int(r["scenario"]) == start + i and int(r["candidate"]) == candidate
        assert int(r["action"]) == candidates[candidate]["action"]
        assert math.isclose(float(r["headway"]), 1 + h * .15, abs_tol=1e-5)
        assert math.isclose(float(r["preferred_speed"]), nominal + delta, abs_tol=1e-5)
        assert r["event"] in ("live", "goal", "crash", "offroad")
        assert all(math.isfinite(float(r[k])) for k in ("time", "x", "y", "v", "min_clear"))
    failures = sum(r["event"] in ("offroad", "crash") for r in group)
    score = sum(int(r["score"]) for r in group)
    assert expected == dict(failures=failures, score_sum=score,
                            goals=sum(r["event"] == "goal" for r in group),
                            stops=sum(r["event"] == "live" and float(r["v"]) < .05 for r in group),
                            min_clearance=min(float(r["min_clear"]) for r in group))
    return failures, -score, candidate


winner = min(verify(rows[i*n:(i+1)*n], 0, i, p["planning"]) for i, p in enumerate(candidates))[2]
assert report["chosen"] == winner and report["action"] == candidates[winner]["action"]
verify(rows[-m:], n, winner, report["held_out"])
print("PASS  Drive plan rows, responses, winner and unseen outcomes")

if "--replay" in sys.argv:
    sys.argv.remove("--replay")
    page = (folder / "replay.html").read_text()
    data, _ = json.JSONDecoder().raw_decode(page.split("const D=", 1)[1])
    assert data["chosen"] == winner * n
    assert data["maneuvers"] == [p["action"] for p in candidates]
    assert data["proposals"] == sum(not p["fallback"] for p in candidates)
    assert data["lanes"] == n * len(candidates) and len(data["responses"]) == n
    events = base64.b64decode(data["meta"], validate=True)
    assert len(events) == 2 * data["lanes"]
    assert len(base64.b64decode(data["paths"], validate=True)) == 6 * data["lanes"] * (data["ticks"] + 1)
    for i, row in enumerate(rows[:-m]):
        kind = ("live", "crash", "offroad", "goal").index(row["event"])
        if kind == 0 and float(row["v"]) < .05:
            kind = 4
        assert events[2*i] == kind and events[2*i+1] <= data["ticks"]
    assert data["runs"][0]["id"] == -1 and 1 <= data["buttons"] <= 6
    for run in data["runs"][1:]:
        i = run["id"]
        assert 0 <= i < data["lanes"]
        assert len(base64.b64decode(run["cars"], validate=True)) == 6 * len(data["cars"]) * (events[2*i+1] + 1)
    print("PASS  Replay commands, outcomes, traffic frames and chosen path")

if len(sys.argv) > 2:
    with (Path(sys.argv[2]) / "branches.csv").open() as stream:
        portable = list(csv.DictReader(stream))
    assert len(portable) == len(rows)
    for r, other in zip(rows, portable):
        for name in ("action", "candidate", "scenario", "actor", "event", "hit"):
            assert r[name] == other[name], (name, r, other)
        for name in ("x", "y", "v", "time", "min_clear"):
            tol = .001 if name in ("time", "min_clear") else .01
            assert abs(float(r[name]) - float(other[name])) <= tol, (name, r, other)
    print("PASS  Metal and portable decision agree on the fixture")

"""Check and summarize the CSVs, then build a self-contained offline viewer."""
import csv
from itertools import groupby, product
import json
from pathlib import Path
import sys

METHODS = ("dense", "sparse", "grouped")
ARMS = ("dense", "grouped", *("test_" + name for name in METHODS))
PLAN = list(product((.4, .7, 1., 1.3, 1.6), (-4, -2, 0, 2, 4)))
TEST = list(product((.55, .85, 1.15, 1.45), (-3, -1, 1, 3)))
NOMINAL = (1., 0)
BATCHES = ("original", "control", "back6", "back10")


def failed(row):
    return row["event"] in ("crash", "offroad")


def rank(group):
    return sum(map(failed, group)), -sum(int(r["score"]) for r in group), int(group[0]["id"])


def stats(rows):
    return dict(failures=sum(map(failed, rows)), goals=sum(r["event"] == "goal" for r in rows),
                stops=sum(r["event"] == "live" and float(r["speed"]) < .05 for r in rows),
                progress=sum(float(r["progress"]) for r in rows) / len(rows),
                clearance=min(float(r["clearance"]) for r in rows))


def summarize(path, first_seed):
    seeds, outcomes = [], {}
    tests = {name: [] for name in METHODS}
    changed = eligible = fragile = goal_seeds = 0

    def encode(r):
        # Intern repeated outcomes only for display. Ranking uses the raw data.
        values = (r["event"], round(float(r["progress"]), 5), round(float(r["clearance"]), 5),
                  round(float(r["speed"]), 5), int(r["hit"]), round(float(r["time"]), 5))
        return outcomes.setdefault(values, len(outcomes))

    with path.open(newline="") as f:
        for seed, group in groupby(csv.DictReader(f), lambda r: int(r["seed"])):
            assert seed == first_seed + len(seeds)
            arms = {name: [] for name in ARMS}
            for r in group:
                arms[r["arm"]].append(r)
            dense = arms["dense"]
            assert [int(r["id"]) for r in dense] == list(range(10000))
            assert {r["scenario"] for r in dense} == {"0"}
            actor, = {int(r["actor"]) for rows in arms.values() for r in rows}
            commands, sparse, grouped = [], [], []
            for idx, rows in groupby(arms["grouped"], lambda r: int(r["id"])):
                rows = list(rows)
                assert [int(r["scenario"]) for r in rows] == list(range(25))
                assert dict(rows[0], arm="dense") == dense[idx]
                responses = {(float(r["headway"]), int(r["offset"])): r for r in rows}
                assert set(responses) == set(PLAN) and responses[NOMINAL] == rows[0]
                sparse.append(rank([rows[0]]))
                grouped.append(rank(rows))
                changed += 0 < grouped[-1][0] < 25
                if not failed(rows[0]):
                    eligible += 1
                    fragile += grouped[-1][0] > 0
                commands.append(dict(id=idx, accel=float(rows[0]["accel"]), steer=float(rows[0]["steer"]),
                                     rows=[encode(responses[case]) for case in PLAN]))
            ids = [c["id"] for c in commands]
            x, y = sorted({i // 100 for i in ids}), sorted({i % 100 for i in ids})
            assert len(x) == len(y) == 20 and {0, 72, 99} <= set(x) and {0, 50, 99} <= set(y)
            assert ids == [100 * i + j for i, j in product(x, y)]
            goal_seeds += any(r["event"] == "goal" for r in arms["grouped"])
            winners = dict(dense=min(rank([r]) for r in dense)[2],
                           sparse=min(sparse)[2], grouped=min(grouped)[2])
            held = {}
            for method, winner in winners.items():
                rows = arms["test_" + method]
                assert {int(r["id"]) for r in rows} == {winner}
                assert [(float(r["headway"]), int(r["offset"])) for r in rows] == TEST
                tests[method].extend(rows)
                held[method] = stats(rows)
            seeds.append(dict(seed=seed, actor=actor, winners=winners, held=held, commands=commands))
    assert len(seeds) == 12
    summary = {name: stats(rows) for name, rows in tests.items()}
    print(f"{path.stem}   changed {changed}/4800   goals possible {goal_seeds}/12   "
          f"fragile {fragile}/{eligible}")
    for name, values in summary.items():
        print(f"  {name:8}", values)
    return dict(seeds=seeds, outcomes=list(outcomes), summary=summary, eligible=eligible,
                fragile=fragile, changed=changed, goalSeeds=goal_seeds)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O to enable result checks")
    out = Path(sys.argv[1])
    data = {b: summarize(out / (b + ".csv"), 101 if b == "original" else 201) for b in BATCHES}
    template = Path(__file__).with_name("map.html").read_text(encoding="utf-8")
    content = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (out / "traffic.html").write_text(template.replace("__DATA__", content), encoding="utf-8")

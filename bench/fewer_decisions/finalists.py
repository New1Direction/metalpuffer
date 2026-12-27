#!/usr/bin/env python3
"""The finalists of PLAN.md on new seeds, against the published recipe with 1,000,000 decisions. Needs numpy.

    python3 bench/fewer_decisions/finalists.py 1        # the best four of search 1, 1,024 policies each
    python3 bench/fewer_decisions/finalists.py 2        # Amendment 1: the best four at each length, 2,048 policies each
"""
import json
import sys

import numpy as np

from recipe_search import HERE, PUBLISHED, machine, shared, summarise, train

LONG, FINALISTS, RATIO, RESAMPLES = 1_000_000, 4, 0.98, 20_000
# First seed, policies, least share of policies with 95 wins, fewest wins allowed for any policy.
ROUNDS = {1: (3_760_030_001, 1_024, 0.993, 0), 2: (3_760_031_025, 2_048, 0.995, 50)}


def ratio_range(control, shorter):
    """Paired 95% bootstrap range over seeds for the ratio of mean returns."""
    draw = np.random.default_rng(20_261_226)
    a, b = (np.array([r for r, _ in side]) for side in (control, shorter))
    pick = draw.integers(0, len(a), (RESAMPLES, len(a)))
    return [float(v) for v in np.percentile(b[pick].mean(1)/a[pick].mean(1), (2.5, 97.5))]


def main():
    number = int(sys.argv[1])
    table = json.loads((HERE/f"results/search-{number}.json").read_text())
    first, policies, share, fewest = ROUNDS[number]
    best = []
    for steps in sorted({r.get("steps", 500_000) for r in table}):
        mine = [dict(r, steps=steps) for r in table if r.get("steps", 500_000) == steps]
        best += sorted(mine, key=lambda r: (-r["mean_return"], -r["at_95"]))[:FINALISTS]
    seeds = range(first, first+policies)
    ledger, study, out = shared(), f"fewer-finalists-{number}", []
    with machine.exclusive():
        control, cost = train(ledger, study, "control", (16, 64), LONG, [(s, PUBLISHED) for s in seeds])
        out.append(dict(name="published recipe, 1,000,000", **summarise(control), **cost))
        for row in best:
            chosen = {k: row[k] for k in PUBLISHED}
            shape = tuple(map(int, row["shape"].split("x")))
            arm = f"{row['shape']}-{row['setting']}" + (f"-{row['steps']}" if number > 1 else "")
            scores, cost = train(ledger, study, arm, shape, row["steps"], [(s, chosen) for s in seeds])
            low, high = ratio_range(control, scores)
            result = dict(name=arm, **summarise(scores), **cost, return_ratio=[low, high], search_return=row["mean_return"],
                          recipe=chosen)
            result["under_50"] = sum(wins < 50 for _, wins in scores)
            result["qualifies"] = result["at_95"] >= share*policies and low >= RATIO and result["lowest"] >= fewest
            out.append(result)
    (HERE/f"runs/finalists-{number}-{cost['launch']}.json").write_text(json.dumps(out, indent=1)+"\n")
    for r in out:
        print(f"{r['name']}: return {r['mean_return']:.4f}, 95+ wins {r['at_95']} of {r['policies']}, won {r['won_percent']:.2f}%, "
              f"lowest {r['lowest']}, {r['train_s']:.1f} s, ratio {[round(v, 4) for v in r.get('return_ratio', [])]}, "
              f"qualifies {r.get('qualifies')}")


if __name__ == "__main__":
    main()

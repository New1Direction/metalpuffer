"""Task-independent initialization grid. Never train in this screen.

Count how often the initial network reaches a sparse goal without any
optimizer step. Rank gains across both games by geometric mean success.
Every recorded prior uses the same held-out development games.
"""
import argparse
import itertools
import math
from collections import defaultdict

from campaign import emit, metadata, output, run, settings


def main(opts):
    grid = list(itertools.product((3.2,4.,5.,6.,7.), (3.,4.,5.), (0.,1.,2.,3.,4.), (3.,4.,5.)))
    ok = True
    scores = defaultdict(list)
    with output(opts.out) as f:
        emit(f,metadata())
        for gain in grid:
            for task in [5,15]:
                flags = settings(task,1_505_000+task*1000,32)
                flags += ["--mode","eval","--layers",1,"--hidden",32,"--encoder","objects",
                          "--zero-value-head","--interaction-gains",",".join(map(str,gain))]
                name = f"{task}-{gain}"
                r = run(f,name,flags,extra=dict(task=task,gains=gain))
                ok &= r["ok"]
                if r["ok"]:
                    scores[gain].append(r["rows"][-1]["success"])
        emit(f,metadata())
    if not ok:
        raise SystemExit("Failures recorded")
    ordered = sorted(scores.items(),key=lambda row: math.prod(row[1]),reverse=True)
    print("Top 5 by joint initial success",ordered[:5])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    main(p.parse_args())

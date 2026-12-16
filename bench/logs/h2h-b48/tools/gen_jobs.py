#!/usr/bin/env python3
"""Write the eval job lists: matched.tsv (same-seed pairs, both seat orders, both modes), rr.tsv (round robin
of every A0 and F agent, both seat orders, stochastic) and fc_jobs.tsv (the follow-up condition FC against F, FS,
A0 and FL). Each matchup's two seat orders share one eval seed."""
import os
import zlib

H2H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = range(1000, 1048)
CONTRASTS = [("F", "A0"), ("FS", "A0"), ("FL", "A0"), ("F", "FS"), ("F", "FL"), ("FL", "FS")]
MATCHED_SEED_BASE = 900_000
RR_SEED_BASE = 1_000_000


def both_orders(tag, a, b, seed, mode):
    return [(tag, a, b, seed, mode), (tag, b, a, seed, mode)]


matched = []
for s in SEEDS:
    for x, y in CONTRASTS:
        for mode in ("stoch", "det"):
            matched += both_orders("m", f"{x}_s{s}", f"{y}_s{s}", MATCHED_SEED_BASE + s, mode)
agents = [f"{c}_s{s}" for c in ("A0", "F") for s in SEEDS]
rr = []
for i, a in enumerate(agents):
    for b in agents[i + 1:]:
        seed = RR_SEED_BASE + zlib.crc32("|".join(sorted((a, b))).encode()) % 1_000_000
        rr += both_orders("rr", a, b, seed, "stoch")
fc = []
for s in SEEDS:
    for x, y in (("F", "FC"), ("FC", "FS"), ("FC", "A0"), ("FC", "FL")):
        for mode in ("stoch", "det"):
            fc += both_orders("fc", f"{x}_s{s}", f"{y}_s{s}", MATCHED_SEED_BASE + s, mode)
for name, jobs in (("matched.tsv", matched), ("rr.tsv", rr), ("fc_jobs.tsv", fc)):
    with open(os.path.join(H2H, name), "w") as f:
        for j in jobs:
            f.write("\t".join(str(v) for v in j) + "\n")
    print(name, len(jobs))

#!/usr/bin/env python3
"""Write every training run's Elo, win rate and ko rate at every 16th iteration, the iterations h2h_analyze.py
reads, and the last, as one gzipped CSV
(the full JSONL logs are 28 MB), and each run's mean clip fraction and approximate KL over iterations 1-768 and
over the whole run. Usage: extract_traj.py TRAIN_DIR OUT.csv.gz SUMMARY.csv"""
import csv
import gzip
import json
import re
import sys
from pathlib import Path

EVERY = 16
EARLY_ITERS = 768  # 101M steps: the early part of the run in the analysis
TRAJ_FRACS = (0.125, 0.25, 0.5, 0.75, 1.0)  # the points h2h_analyze.py reads
NAME_RE = re.compile(r"^(A0|F|FL|FS|FC)_s(\d+)_B_1\.jsonl\.gz$")


def main() -> int:
    train, out, summary_out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    files = sorted(p for p in train.iterdir() if NAME_RE.match(p.name))
    summary = []
    with gzip.open(out, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cond", "seed", "iter", "steps", "elo", "win_rate", "ko_rate"])
        for p in files:
            cond, seed = NAME_RE.match(p.name).groups()
            with gzip.open(p, "rt") as g:
                recs = [json.loads(line) for line in g if line.strip()]
            keep = {round(frac * recs[-1]["iter"]) for frac in TRAJ_FRACS}
            for i, r in enumerate(recs):
                if r["iter"] % EVERY == 0 or r["iter"] in keep or i == len(recs) - 1:
                    w.writerow([cond, seed, r["iter"], r["steps"], r["elo"], r["win_rate"], r["ko_rate"]])
            early = [r for r in recs if r["iter"] <= EARLY_ITERS]
            summary.append([cond, seed] + [f"{sum(r[k] for r in part) / len(part):.6g}"
                                           for k in ("clipfrac", "kl") for part in (early, recs)])
    with open(summary_out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cond", "seed", "clipfrac_early", "clipfrac_all", "kl_early", "kl_all"])
        w.writerows(summary)
    print(f"{len(files)} runs written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

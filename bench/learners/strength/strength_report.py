"""Cluster on matched training seeds. Score both seats before any resampling."""
from collections import Counter
import csv
from statistics import mean, median, stdev

import numpy as np


def summary(rows):
    if len(rows)!=2048 or Counter((x["train_first"],x["play_first"]) for x in rows)!=Counter(
        {(i,j):512 for i in ("before","after") for j in ("before","after")}):
        raise ValueError("Expected the complete balanced study")
    rng = np.random.Generator(np.random.PCG64(27709812))
    d = np.array([x["difference"] for x in rows],dtype=np.float64)
    samples = np.empty(20_000)
    for start in range(0,len(samples),200):
        draws = rng.integers(len(rows),size=(200,len(rows)))
        samples[start:start+200] = d[draws].mean(axis=1)
    lo,hi = np.quantile(samples,[.025,.975])
    if lo-.10>=-2:
        result = "passed the direct-play non-inferiority check"
    elif hi+.10 < -2:
        result = "showed an adverse change beyond the two-point limit"
    else:
        result = "was inconclusive at the two-point limit"
    return d.mean(),lo,hi,result


def subset(title,rows):
    def avg(key):
        return mean(r[key] for r in rows)
    return (f'| {title} | {len(rows):,} | {avg("seat_zero"):.3%} | {avg("seat_one"):.3%} | '
            f'{avg("score"):.3%} | {avg("difference"):+.3f} |')


def render(rows):
    effect,lo,hi,result = summary(rows)
    feature = mean(x["score"] for x in rows)
    def field(key):
        return [r[key] for r in rows]
    def by_arm(kind):
        f = field("after_"+kind)
        c = field("before_"+kind)
        return f"| {median(c):.4f} | {median(f):.4f} | {mean(f)-mean(c):+.4f} |"
    lines = ["# Direct Duel Arena comparison", "",
             "[Frozen follow-up](PLAN.md) · [Reproduction](README.md) · "
             "[Shipping regression](../REGRESSIONS.md)", "",
             f"The feature build **{result}** against the original. Its mean "
             f"score was **{feature:.3%}** of points. The paired difference was "
             f"{effect:+.3f} percentage points, with a two-sided 95% interval of "
             f"[{lo:+.3f}, {hi:+.3f}]. Allowing for printed precision gives "
             f"[{lo-.1:+.3f}, {hi+.1:+.3f}]. A difference of zero means 50% for each build.", "",
             "The training run is the sampling unit. We paired 2,048 fresh seeds, "
             "with 4,096 independently trained models in total, and no timeout, "
             "numerical failure or omitted pair. Each final model played one "
             "match in each seat against its opposite build trained on the same "
             "seed. Each match used 81,920 games and stochastic actions in the "
             "original referee. Across both seat orders this gives 335,544,320 "
             "games. The setup seed is separate.", "",
             "A win earns one point and a draw earns half. The difference is "
             "feature score minus original score, averaged within training pair "
             "first. An advantage of one percentage point over 50% therefore "
             "corresponds to a two-point difference. The interval resamples the "
             "2,048 complete pairs 20,000 times. The decision requires a lower "
             "bound of −2 points after a further 0.10 points of protection against "
             "rounding. Small changes to the last reported games are possible "
             "under a new GPU replay. The rounding allowance is for printing "
             "only.", "", "## Paired results", "",
             "All score columns below are from the feature policy's perspective. "
             "The four order subsets are descriptive and overlap.", "",
             "| Subset | Pairs | Seat 0 | Seat 1 | Mean score | Difference (pp) |",
             "|---|---:|---:|---:|---:|---:|",
             subset("All",rows)]
    for key,part in (("train_first","trained first"),("play_first","first in seat 0")):
        for side,desc in (("before","Original"),("after","Feature")):
            lines.append(subset(desc+" "+part,[r for r in rows if r[key]==side]))
    scores = field("score")
    ties = sum(abs(x-.5)<1e-10 for x in scores)
    better = sum(x>.5+1e-10 for x in scores)
    lines += ["",f"At printed precision, the feature policy scored above half in "
              f"{better:,} pairs, exactly half in {ties:,} and below half in "
              f"{len(rows)-better-ties:,}. The standard deviation of the "
              f"seat-averaged score was {stdev(scores):.3%}.", "",
              "## Adaptive training on these seeds", "",
              "| Metric | Original median | Feature median | Mean difference |",
              "|---|---:|---:|---:|",
              "| Training Elo "+by_arm("elo"),"| Printed final return "+by_arm("return"),"",
              "Each training process sampled its own self-play pool and adjusted "
              "the CPU workload to local timing. It only shared the seed with the "
              "other trainer. Direct matches above use the same referee, no "
              "training updates, and the full saved final policies. This follow-up "
              "investigates the difference in the initial 48 Elo pairs. It cannot "
              "recover those particular policies or establish strength against "
              "other opponent distributions. The original timing and return "
              "decisions remain separate.", ""]
    return "\n".join(lines)


def publish(rows,report,table):
    lines = render(rows)
    if report:
        with report.open("x") as f:
            f.write(lines)
    if table:
        with table.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(lines)

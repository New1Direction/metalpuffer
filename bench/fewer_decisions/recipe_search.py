#!/usr/bin/env python3
"""The searches of PLAN.md: 64 settings each, first in six shapes, then in one shape at two shorter lengths.

    python3 bench/fewer_decisions/recipe_search.py 1          # six shapes, 64 policies per setting, 500,000 decisions
    python3 bench/fewer_decisions/recipe_search.py 2          # Amendment 1: 96 per setting, 400,000 and 450,000 decisions
    python3 bench/fewer_decisions/recipe_search.py --rehearse # one small shape, on seeds that count for nothing
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"substrate"))
import machine
import runs
from ledger import shared

SHAPES = ((16, 64), (16, 32), (16, 16), (8, 64), (8, 32), (32, 32))
SETTINGS, COPIES, STEPS, FIRST, DRAW = 64, 64, 500_000, 3_760_000_001, 20_261_226
PUBLISHED = dict(lr=0.012, entropy=0.01, clip=0.2, gamma=0.99, lam=0.95, vf=0.5, norm=0.5, beta1=0.9, beta2=0.999)


def log_uniform(draw, low, high):
    return low*(high/low)**draw.random()


def settings(count=SETTINGS):
    """The published recipe first, then random ones. The same list every time."""
    draw = random.Random(DRAW)
    found = [PUBLISHED]
    while len(found) < count:
        found.append(dict(
            lr=log_uniform(draw, 0.004, 0.03), entropy=log_uniform(draw, 0.001, 0.03), clip=draw.uniform(0.1, 0.4),
            gamma=1-log_uniform(draw, 0.005, 0.05), lam=1-log_uniform(draw, 0.02, 0.2), vf=log_uniform(draw, 0.25, 1.0),
            norm=log_uniform(draw, 0.25, 2.0), beta1=draw.choice((0.8, 0.9)), beta2=draw.choice((0.99, 0.997, 0.999))))
    return [{k: float(f"{v:.6g}") for k, v in s.items()} for s in found]


def narrower(count=SETTINGS):
    """Amendment 1: settings near the finalists, where almost no policy got stuck."""
    draw = random.Random(DRAW+1)
    found = [dict(lr=0.0285, entropy=0.015, clip=0.19, gamma=0.985, lam=0.938, vf=0.62, norm=1.19, beta1=0.8, beta2=0.997)]
    while len(found) < count:
        found.append(dict(
            lr=log_uniform(draw, 0.016, 0.045), entropy=log_uniform(draw, 0.008, 0.03), clip=draw.uniform(0.1, 0.3),
            gamma=1-log_uniform(draw, 0.01, 0.045), lam=1-log_uniform(draw, 0.025, 0.12), vf=log_uniform(draw, 0.3, 1.2),
            norm=log_uniform(draw, 0.3, 2.0), beta1=draw.choice((0.7, 0.8, 0.85)), beta2=draw.choice((0.995, 0.997, 0.999))))
    return [{k: float(f"{v:.6g}") for k, v in s.items()} for s in found]


def line(seed, s):
    return ",".join(map(str, (seed, "adamw", 1, 1, s["lr"], s["entropy"], s["clip"], s["gamma"], s["lam"], s["vf"], s["norm"],
                              0, s["beta1"], s["beta2"], 1e-5, 0.95)))


def command(shape, steps, rows):
    envs, horizon = shape
    return ["./metalpuffer", "--env", "minigrid-fourrooms", "--learners", len(rows), "--envs-per-learner", envs,
            "--steps-per-learner", steps, "--fp16", "--minibatches", 1, "--eval-episodes", 100, "--encoder", "relative",
            "--arch", "mlp", "--obs", "full", "--hidden", 32, "--layers", 1, "--epochs", 2, "--horizon", horizon,
            "--zero-value-head", "--eval-at", steps]


def train(ledger, study, arm, shape, steps, rows):
    """Train one policy per row of (seed, setting) and return the scores in the same order."""
    folder = HERE/"runs"
    folder.mkdir(exist_ok=True)
    listing = folder/f"{study}-{arm}.csv"
    listing.write_text("".join(line(seed, s)+"\n" for seed, s in rows))
    done = runs.launch(ledger, study, arm, [*command(shape, steps, rows), "--hyper-file", listing, "--jsonl", "-"],
                       folder, timeout=600)
    if not done["ok"]:
        raise RuntimeError(f"{arm}: {done['reason']}")
    scores, total = {}, None
    with open(done["output"]) as f:
        for r in map(json.loads, f):
            if r["type"] == "policy" and r["steps"] == steps:
                scores[r["seed"]] = (r["eval_return"], round(100*r["eval_success"]))
            elif r["type"] == "summary":
                total = r
    if total is None or total["faults"] or set(scores) != {seed for seed, _ in rows}:
        raise RuntimeError(f"{arm}: incomplete or faulty run")
    return [scores[seed] for seed, _ in rows], dict(train_s=total["train_s"], million_decisions_per_s=total["sps"]/1e6,
                                                    launch=done["launch"], swap_peak=done["memory"]["swap_peak"])


def summarise(scores):
    returns, wins = zip(*scores)
    return dict(mean_return=statistics.fmean(returns), won_percent=statistics.fmean(wins),
                at_95=sum(w >= 95 for w in wins), policies=len(wins), lowest=min(wins))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("number", type=int, nargs="?", choices=(1, 2))
    p.add_argument("--rehearse", action="store_true")
    args = p.parse_args()
    if bool(args.number) == args.rehearse:
        p.error("choose search 1 or 2, or --rehearse")
    if args.rehearse:
        study, arms, copies, first, chosen = "fewer-rehearsal", [(SHAPES[1], 20_000)], 2, 991_300_001, settings(32)
    elif args.number == 1:
        study, arms, copies, first, chosen = "fewer-search-1", [(s, STEPS) for s in SHAPES], COPIES, FIRST, settings()
    else:
        study, arms, copies, first, chosen = "fewer-search-2", [((16, 64), n) for n in (400_000, 450_000)], 96, 3_760_040_001, narrower()
    ledger, table = shared(), []
    with machine.exclusive():
        for shape, steps in arms:
            rows = [(first+i*copies+j, s) for i, s in enumerate(chosen) for j in range(copies)]
            arm = f"{shape[0]}x{shape[1]}" if args.number != 2 else f"{steps}"
            scores, cost = train(ledger, study, arm, shape, steps, rows)
            for i, s in enumerate(chosen):
                table.append(dict(shape=f"{shape[0]}x{shape[1]}", steps=steps, setting=i, **summarise(scores[i*copies:(i+1)*copies]), **s))
            mine = sorted(table[-len(chosen):], key=lambda r: (-r["mean_return"], -r["at_95"]))
            old = next(r for r in mine if r["setting"] == 0)
            print(arm, json.dumps(cost), "setting 0", round(old["mean_return"], 4), old["at_95"],
                  "best", [(r["setting"], round(r["mean_return"], 4), r["at_95"]) for r in mine[:4]], flush=True)
    path = HERE/("runs/rehearsal.json" if args.rehearse else f"runs/search-{args.number}-{cost['launch']}.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(sorted(table, key=lambda r: (-r["mean_return"], -r["at_95"])), indent=1)+"\n")


if __name__ == "__main__":
    main()

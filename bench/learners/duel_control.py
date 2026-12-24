#!/usr/bin/env python3
"""Run the existing bidirectional Duel trace diagnostic on the two release commits."""
import argparse
from pathlib import Path
from random import Random
import subprocess
import sys

HOME = Path(__file__).resolve().parents[1]/"flash_regression"
sys.path.insert(0,str(HOME))
import run
import audit

BASE = "b97b089bbee59b11b5aac650b93e522a0a3711f9"
original = run.schedule


def assignments(kind,setup):
    jobs = original(kind,setup)
    for job in jobs:
        old = job["seed"]
        job["seed"] = old+9_000
        job["label"] = job["label"].replace(str(old),str(job["seed"]))
    return jobs


def release_assignments(kind,setup):
    """Exercise both schedule directions on the seeds used in the last shipping check."""
    if kind!="diagnostic":
        raise ValueError(kind)
    rng = Random(610304)
    seeds = [274000] if setup else list(range(274001,274049))
    rng.shuffle(seeds)
    first = ["before"] if setup else ["before","after"]*24
    rng.shuffle(first)
    return [dict(label=f"B-{seed}-{source}",seed=seed,game="B",first=source)
            for seed,side in zip(seeds,first,strict=True)
            for source in (side,run.other(side))]


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("build","setup","run","audit","verify"))
    p.add_argument("work",type=Path)
    p.add_argument("--feature",help="Git commit to compare, recorded in the build plan")
    p.add_argument("--post-profile",action="store_true",help="Use the corrected binary on all 48 shipping seeds")
    args = p.parse_args()
    if args.post_profile:
        target = "4c8cc820d72ba9fa07822d323985ab2cd5c8f81c"
        if args.feature and args.feature!=target:
            p.error("The post-profile revision is fixed")
        args.feature = target
    dest = args.work.resolve()
    if args.action=="build":
        feature = subprocess.check_output(["git","rev-parse","--verify",(args.feature or "HEAD")+"^{commit}"],
                                          cwd=HOME,text=True).strip()
    else:
        feature = run.read(dest/"evidence/build-shipping/after.json")["pin"]
        if args.feature and args.feature!=feature:
            p.error("Feature pin differs from built binary")
    run.PINS.update(before=BASE,after=feature)
    run.schedule = audit.schedule = release_assignments if args.post_profile else assignments
    if args.action=="build":
        for kind in run.KINDS:
            run.make(dest,kind)
    elif args.action in ("setup","run"):
        run.launch(dest,"diagnostic",args.action=="setup")
    else:
        audit.check(dest/"evidence","diagnostic",args.action=="audit")

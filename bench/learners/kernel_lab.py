#!/usr/bin/env python3
"""Run a balanced optimization screen. Refuse drift by seed, including final games."""
import argparse
import hashlib
import io
from pathlib import Path
import random
import statistics

import campaign
from campaign import emit, metadata, output, run, settings


def options(study):
    if study == "tiles":
        return {t:["--tiles",t] for t in ("8x16x8","16x16x8","16x32x8","32x16x8",
                                         "32x32x8","32x64x8","32x32x16","32x32x32","32x32x64")}
    if study == "groups":
        return {str(g):["--rollout-groups",g] for g in (2,3,4,6,8)}
    if study == "scheduling":
        return {f"q{q}-u{u}":["--queue-depth",q,"--chunk",u]
                for q,u in ((1,1),(1,4),(2,2),(2,4),(2,8),(3,8),(3,16))}
    return {"candidate":[]}


def fingerprint(rows):
    import json
    trajectory = []
    for row in rows:
        if row["type"] == "policy":
            trajectory.append({k:v for k,v in row.items() if k not in ("train_s","evaluation_s")})
    assert trajectory and len(trajectory) == rows[0]["learners"]
    return hashlib.sha256(json.dumps(trajectory,sort_keys=True).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("study",choices=["tiles","groups","scheduling","compare"])
    p.add_argument("out")
    p.add_argument("--control-dir",type=Path,help="archived binary, headers and shaders")
    p.add_argument("--control-commit",default="")
    p.add_argument("--task",type=int,default=1)
    p.add_argument("--steps",type=int,default=8192)
    p.add_argument("--n",type=int,default=512)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--flags",nargs=argparse.REMAINDER,default=[])
    args = p.parse_args()
    candidates = options(args.study)
    original = campaign.ROOT
    if args.control_dir:
        candidates["control"] = []
    elif args.study == "compare":
        p.error("need --control-dir for compare")
    data = {k:[] for k in candidates}
    ok = True
    with output(args.out) as f:
        emit(f,metadata())
        if args.control_dir:
            info = metadata()
            info["event"] = "control"
            info["commit"] = args.control_commit
            info["binary"] = hashlib.sha256((args.control_dir/"metalpuffer").read_bytes()).hexdigest()
            info.pop("sources")
            emit(f,info)
        for rep in range(args.repeats+1):
            flags = settings(args.task,850_000+rep*5000,args.n,args.steps)+[
                     "--eval-episodes",16,*args.flags]
            if rep == 0:
                flags += ["--profile"]
            order = list(candidates)
            random.Random(7591+rep).shuffle(order)
            if len(order) == 2 and rep:
                order = list(candidates)[::1 if rep%2 else -1]
            expected = None
            for variant in order:
                campaign.ROOT = args.control_dir if variant == "control" else original
                rec = run(io.StringIO(),f"{variant}-{rep}",flags+candidates[variant],
                          extra=dict(rep=rep,variant=variant))
                campaign.ROOT = original
                if rec["ok"]:
                    key = fingerprint(rec["rows"])
                    if expected is None:
                        expected = key
                    rec["identical"] = key == expected
                    rec["policy_fingerprint"] = key
                    ok &= rec["identical"]
                    if rep:
                        data[variant].append(rec["rows"][-1]["sps"]*1e-6)
                    rec["rows"] = [r for r in rec["rows"] if r["type"] not in ("initial","policy")]
                else:
                    ok = False
                emit(f,rec)
        emit(f,metadata())
    print("identical",ok)
    for key, values in data.items():
        if values:
            print(key, "median M/s", round(statistics.median(values),4))
    if not ok:
        raise SystemExit("candidate drift or failure")


if __name__ == "__main__":
    main()

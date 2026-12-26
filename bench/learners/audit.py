#!/usr/bin/env python3
"""Audit native process records. Invalid data fails even when scores are high."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

from campaign import TASKS, read
from learner_stats import describe, compare, crossings, RNG, RESAMPLES
from meter import measure
from quality import HERE, FILE, POINTS, GAMES, GATES, N, trials
from validate import insist, validate


# Only these three pinned builds predate the quality runner's uptime brackets.
# A row in an archive cannot opt into a different timing bound by adding a field.
SINGLE_CLOCK = {
    "estimate": "725ec8ba039ddeba994cd564dc6fa92ade2617a3958c8310a7f14153184b0c68",
    "smoke": "818a65034a6c5cf6ceb3436eb38945715b60d9b283b46b13fd2e155bc1436537",
    "confirm": "0c6d843b0a3c2d695b31498e65086636c10355ed71ee0a02fa1de24018d0a99f",
}


def account(filename,task,stage,config):
    records = iter(read(filename))
    start = next(records)
    design = next(records)
    conf = config.read_bytes()
    recipes = json.loads(conf)
    insist(start["event"]=="machine" and design["event"]=="design","unidentified run")
    insist(design["stage"]==stage and design["config_sha"]==hashlib.sha256(conf).hexdigest(),
           "unexpected config",filename)
    insist(design["task"]==task and design["gate"]==GATES[task] and design["recipes"]==recipes
           and tuple(design["points"])==POINTS and design["episodes"]==GAMES,"wrong design",task)
    dual_clock = start["sources"] != SINGLE_CLOCK[stage]
    expected = list(trials(recipes,task,stage))
    insist(design["order"]==[[arm,cmd[cmd.index("--seed")+1]] for arm,cmd in expected],
           "unexpected order",filename)
    initial = defaultdict(dict)
    policies = defaultdict(dict)
    times = defaultdict(dict)
    solo_train, solo_wall, solo_peak = [],[],[]
    summaries = {}
    checks = {}
    prior_exit = 0
    total_eval = 0
    for k,spec in enumerate(expected):
        r = next(records)
        g,weights,out = validate(r,task,k,spec,dual_clock=dual_clock)
        arm = spec[0]
        total_eval += g["summary"][0]["evaluation_decisions"]
        insist(prior_exit<=r["launch_ns"],"overlapping jobs")
        prior_exit = r["exit_ns"]
        insist(initial[arm].keys().isdisjoint(weights),"duplicate training seed")
        initial[arm].update(weights)
        policies[arm].update(out)
        if arm=="single":
            solo_train.append(g["summary"][0]["train_s"])
            solo_wall.append(r["process_s"])
            solo_peak.append(g["summary"][0]["peak_footprint"])
        else:
            summaries[arm] = g["summary"][0]
        if arm=="population":
            population = r
            shape = g["config"][0]
            setup = g["ready"][0]
            curve = g["point"]
        for interval in g["interval"]:
            wall = (interval["reported_ns"]-r["launch_ns"])*1e-9
            for seed in weights:
                times[arm][seed,interval["steps"]] = wall
    sensor = next(records)
    finish = next(records)
    insist(sensor["event"]=="power" and finish["event"]=="machine" and next(records,None) is None,
           "trailing or missing records",filename)
    for field in ("binary","sources","cpu","ram","compiler","system"):
        insist(start[field]==finish[field],"provenance changed",field)
    checks.update(sha256=hashlib.sha256(filename.read_bytes()).hexdigest(),binary=start["binary"],
                  sources=start["sources"],name=TASKS[task],task=task,jobs=len(expected),
                  commit=start["commit"],total_eval_steps=total_eval)
    if stage=="estimate":
        return dict(**checks,train_s=solo_train[0],process_s=solo_wall[0])
    keys = sorted(initial["population"])
    n = len(keys)
    insist(n==(N if stage=="confirm" else 3),"pair count",n)
    for arm in ("initial","uniform","single"):
        insist(initial["population"]==initial[arm],"initial policy or optimizer mismatch",arm)
    ignore = {"learner","train_s","evaluation_s"}
    different = []
    for key,p in policies["population"].items():
        q = policies["single"][key]
        insist(p.keys()==q.keys(),"different per-seed fields",key)
        changes = [k for k in p if k not in ignore and p[k]!=q[k]]
        if changes:
            different.append([*key,changes])
    checks.update(n=n,comparisons=len(policies["population"]),divergences=len(different),
                  first_divergence=different[0] if different else None)
    final = summaries["population"]
    energy = measure(sensor["rows"],population)
    checks["energy"] = energy
    solved = sum(policies["population"][i,POINTS[-1]]["eval_success"]>=GATES[task] for i in keys)
    if energy.get("process") and solved:
        energy["J_per_solved_policy"] = energy["process"]["J"]/solved
    if energy.get("active"):
        energy["J_per_M"] = energy["active"]["J"]*1e6/final["training_decisions"]
    for pt in curve:
        pt["launch_to_verified_s"] = times["population"][keys[0],pt["steps"]]
        pt["policies_meeting_gate"] = sum(policies["population"][s,pt["steps"]]["eval_success"]
                                           >=GATES[task] for s in keys)
    target = next((x for x in curve if x["mean_success"]>=GATES[task]),None)
    checkpoints = [compare(policies,keys,task,at) for at in (100_000,1_000_000)]
    return dict(**checks,config=shape,setup=setup,gate=GATES[task],train=final,
                process_s=population["process_s"],policies_per_min=60*n/final["train_s"],
                single_train=describe(solo_train),single_process=describe(solo_wall),
                single_peak=describe(solo_peak),single_train_total=sum(solo_train),
                single_process_total=sum(solo_wall),curve=curve,cohort_crossing=target,
                policy_crossing={arm:crossings(policies,keys,task,arm,times) for arm in ("population","single")},
                checkpoints=checkpoints)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["estimate","smoke","confirm"],default="confirm")
    p.add_argument("--data",type=Path)
    p.add_argument("--config",type=Path,default=FILE)
    p.add_argument("--tasks",type=int,nargs="+",choices=range(len(TASKS)),default=range(len(TASKS)))
    p.add_argument("--json",type=Path)
    p.add_argument("--strict",action="store_true",help="nonzero exit on quality misses")
    args = p.parse_args()
    if args.stage=="confirm" and args.config.resolve()!=FILE.resolve():
        p.error("confirmation needs the predefined config")
    root = args.data or HERE/"raw"/args.stage
    reports = []
    misses = []
    insist(len(set(args.tasks))==len(args.tasks),"duplicate tasks")
    for i in args.tasks:
        name = TASKS[i]
        r = account(root/(name+".jsonl.gz"),i,args.stage,args.config)
        reports.append(r)
        if args.stage=="estimate":
            print(name,round(r["process_s"],3),"seconds")
            continue
        for q in r["checkpoints"]:
            if not q["passes"]:
                misses.append((name,q["at"]))
        a,b = r["checkpoints"]
        print(f"{name:18} {r['n']:3} pairs  {r['train']['sps']/1e6:7.2f}M/s  "
              f"{r['train']['train_s']:6.2f}s  "
              f"100K {a['metrics']['eval_success']['mean']:6.1%}  "
              f"1M {b['metrics']['eval_success']['mean']:6.1%}  "
              f"mismatches {r['divergences']}",flush=True)
    insist(len({r["binary"] for r in reports})==1 and len({r["sources"] for r in reports})==1,
           "mixed engine versions")
    if args.json:
        with args.json.open("x") as f:
            json.dump(dict(stage=args.stage,bootstrap_seed=RNG,replicates=RESAMPLES,
                           misses=misses,results=reports),f,sort_keys=True,indent=1,allow_nan=False)
            print(file=f)
    if args.stage=="estimate":
        return
    comparisons = sum(r["comparisons"] for r in reports)
    pairs = sum(r["n"] for r in reports)
    insist(all(not r["divergences"] for r in reports),"nonidentical trajectories")
    print(f"PASS {pairs} pairs, {comparisons} identical policy records, {pairs*GAMES} final population games")
    print(f"{args.stage} quality gates passed {2*len(reports)-len(misses)}/{2*len(reports)}",misses)
    if args.strict and misses:
        sys.exit(2)


if __name__=="__main__":
    main()

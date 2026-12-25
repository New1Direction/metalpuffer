"""Replay the registered analysis of variable late training epochs."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from study import GAMES, GATES, ORDER, POINTS, TASKS, design, insist, jobs, seeds
from campaign import read
from learner_stats import RESAMPLES, describe, paired
from meter import measure
from validate import validate


def comparison(rows,keys,task,budget,ref,base=9_800_103):
    at = (100_000,1_000_000)[budget]
    seed = base+10*task+budget
    def column(arm,field):
        point = 0 if arm in ("initial","uniform") else at
        return [rows[arm][s,point]["eval_"+field] for s in keys]
    x = np.array([column(arm,k) for arm in ("scheduled",ref) for k in ("return","success")]
                 +[column("uniform","return"),column("initial","return")],float).T
    means = x.mean(axis=0)
    ci = paired(x,seed)
    absolute = min(means[1],means[3])>=GATES[task] and min(means[0],means[2])>means[4]
    lower = ci["return_ratio"]
    relative = lower is not None and lower[0]>=.98 and ci["success_difference"][0]>=-.02
    return dict(at=at,reference=ref,seed=seed,absolute=bool(absolute),relative=relative,
                passes=bool(absolute and relative),intervals=ci,
                ratio=float(means[0]/means[2]) if means[2]>0 else None,
                difference=float(means[1]-means[3]))


def stable(policy):
    return {k:v for k,v in policy.items() if k not in ("train_s","evaluation_s","learner")}


def check(folder,task,pilot,repeat=None,accumulator=None):
    with_singles = not pilot and repeat in (None,0)
    file = folder/(TASKS[task]+".jsonl.gz")
    events = iter(read(file))
    start = next(events)
    insist(start["event"]=="machine" and next(events)==design(task,pilot,repeat),"plan",task)
    initial = defaultdict(dict)
    records = defaultdict(dict)
    runs = {}
    solo = []
    checked = 0
    last_exit = 0
    first = None
    for i,(role,arm,cmd) in enumerate(jobs(task,pilot,repeat)):
        r = next(events)
        insist(r["role"]==role and r["event"]=="run" and r["label"]==f"{role}-{TASKS[task]}-{i}",
               "wrong command order",i)
        insist(r["launch_ns"]>last_exit and "uptime_launch_ns" in r,"clock",i)
        first = first or r["launch_ns"]
        last_exit = r["exit_ns"]
        g,models,points = validate(r,task,i,(arm,cmd))
        c,s = g["config"][0],g["summary"][0]
        insist(c["epochs"]==(3 if task==5 else 4) and s["peak_footprint"]<8e9,"recipe or memory",task)
        insist(initial[role].keys().isdisjoint(models),"duplicate",task,role)
        initial[role].update(models)
        records[role].update(points)
        if role in ("scheduled","fixed"):
            runs[role] = (r,g)
        if role=="single":
            solo.append([s["train_s"],r["process_s"],s["peak_footprint"]])
        checked += 1
    sensor = next(events)
    end = next(events)
    insist(end["event"]=="machine" and sensor["event"]=="power" and next(events,None) is None,"records")
    for k in ("sources","binary","compiler","system","cpu","ram"):
        insist(start[k]==end[k],"provenance",k)
    keys = seeds(task,pilot,repeat)
    n = len(keys)
    insist(len(initial)==(5 if with_singles else 4) and set(initial["scheduled"])==set(keys),"cohort")
    for name,values in initial.items():
        insist(values==initial["scheduled"],"initialization differs",name)
    prefix = matches = 0
    for key,p in records["scheduled"].items():
        if key[1]<=100_000:
            insist(stable(p)==stable(records["fixed"][key]),"prefix mismatch",key)
            prefix += 1
        if with_singles:
            insist(stable(p)==stable(records["single"][key]),"solo differs",key)
            matches += 1
    insist(prefix==3*n and matches==(len(POINTS)*n if with_singles else 0),"matching counts")
    by_arm = {}
    for name,(r,g) in runs.items():
        curve = []
        prior = 0
        for j,at in enumerate(POINTS):
            policies = [records[name][s,at] for s in keys]
            w = [p["eval_success"] for p in policies]
            interval = g["interval"][j]
            train = g["point"][j]["train_s"]
            insist(train>prior,"training clock",name,at)
            prior = train
            curve.append(dict(at=at,wins=describe(w),reward=describe([p["eval_return"] for p in policies]),
                              entropy=describe([p["entropy"] for p in policies]),
                              grad_norm=describe([p["grad_norm"] for p in policies]),
                              zero=sum(y==0 for y in w),solved=sum(y>=GATES[task] for y in w),
                              train_s=train,verified_s=(interval["reported_ns"]-r["launch_ns"])*1e-9))
        by_arm[name] = dict(energy=measure(sensor["rows"],r),exit_s=r["process_s"],curve=curve,
                            start=g["ready"][0],summary=g["summary"][0])
    if pilot:
        insist(all(a["curve"][-1]["wins"]["mean"]>GATES[task] for a in by_arm.values()),
               "pilot gate",TASKS[task])
    if repeat is None:
        refs = ("fixed","single") if with_singles else ("fixed",)
        comparisons = [comparison(records,keys,task,budget,ref) for budget in (0,1) for ref in refs]
    else:
        # Store only the rows needed to resample across all ten groups.
        for role,observations in records.items():
            out = accumulator[role]
            insist(out.keys().isdisjoint(observations),"duplicate cohort")
            out.update({key:(dict(eval_return=row["eval_return"],eval_success=row["eval_success"]))
                        for key,row in observations.items() if key[1] in (0,100_000,1_000_000)})
        comparisons = []
    output = dict(task=task,gate=GATES[task],n=n,arms=by_arm,prefix=prefix,solo=matches,
                  comparisons=comparisons,sha256=sha256(file.read_bytes()).hexdigest(),jobs=checked,
                  first=first,last=last_exit,trained_eval_games=n*GAMES*len(POINTS)*(3 if with_singles else 2),
                  control_games=n*2*GAMES,commit=start["commit"],binary=start["binary"],source=start["sources"])
    if solo:
        output["single_cost"] = dict(train_s=sum(a for a,b,c in solo),exit_s=sum(b for a,b,c in solo),
                                     peak=max(c for a,b,c in solo))
    return output


def audit(root,pilot):
    rows = [check(root,t,pilot) for t in ORDER]
    insist({f.name for f in root.iterdir()}=={TASKS[i]+".jsonl.gz" for i in ORDER},"incomplete run set")
    insist(all(a["last"]<b["first"] for a,b in zip(rows,rows[1:])),"order")
    insist(len({(r["binary"],r["source"]) for r in rows})==1,"mixed builds")
    misses = []
    for item in rows:
        t = TASKS[item["task"]]
        for name,d in item["arms"].items():
            print(t,name,f'{d["summary"]["train_s"]:.4f}s',
                  *(f'{p["wins"]["mean"]:.2%}' for p in d["curve"]))
        for comp in item["comparisons"]:
            if not comp["passes"]:
                misses.append([t,comp["at"],comp["reference"]])
    return dict(pilot=pilot,replicates=RESAMPLES,rows=rows,misses=misses)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--json",type=Path)
    args = p.parse_args()
    result = audit(args.root,args.pilot)
    if args.json:
        with args.json.open("x") as f:
            print(json.dumps(result,sort_keys=True,allow_nan=False),file=f)
    print("Accounting and identity checks passed.",
          sum(r["prefix"] for r in result["rows"]),"prefix checks,",
          sum(r["solo"] for r in result["rows"]),"solo comparisons.")
    print("All paired checks outside the pilot acceptance rule" if args.pilot else "Paired gate misses",
          result["misses"])

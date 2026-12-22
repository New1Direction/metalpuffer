"""Audit standalone pairing and perform paired complete-recipe contrasts."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from collect import (TASKS, FACTORS, GAMES, GATES, POINTS, commands, schedule, complete,
                     design, enabled, group, insist, key)
from campaign import read
from learner_stats import compare, describe, paired, RESAMPLES
from meter import measure
from validate import validate

BUDGETS = (100_000,1_000_000)


def stable(p):
    return {k:v for k,v in p.items() if k not in ("learner","train_s","evaluation_s")}


def recipe(c,t,m,args,neutral=False):
    names = enabled(t,m)
    if neutral:
        insist(t==15 and m in (1,3) and c["action_bias"]==[0]*7,"neutral override")
        names.append("bias")
    for label,field in (("interaction","interaction_init"),("history","history"),
                        ("items","item_memory"),("bias","action_bias")):
        insist(bool(c[field])==(label in names),"wrong option",t,m,field)
    for option,field in (("--action-bias","action_bias"),("--interaction-gains","interaction_gains")):
        if option in args:
            insist(c[field]==list(map(float,args[args.index(option)+1].split(","))),"magnitude",t,m)
    inputs = (96 if t==10 else 160)+16*("items" in names)+32*("history" in names)
    insist(c["inputs"]==inputs and c["arch"]==("mingru" if t==10 else "mlp")
           and c["hidden"]==(16 if t==10 else 32) and c["layers"]==1 and c["fp16"]
           and c["zero_value_head"] and not c["epoch_schedule"] and not c["refresh_gae"],"model",t,m)


def snapshot(policies,seeds,at,goal):
    rows = [policies[s,at] for s in seeds]
    metrics = {k:describe([r[k] for r in rows]) for k in
               ("eval_return","eval_success","train_return","entropy","grad_norm","clip_fraction")}
    return dict(at=at,metrics=metrics,met=sum(p["eval_success"]>=goal for p in rows),
                zero=sum(p["eval_success"]==0 for p in rows))


def check_one(folder,t,m,pilot,neutral=False):
    stem = key(t,m)
    f = folder/(stem+".jsonl.gz")
    events = iter(read(f))
    host = next(events)
    insist(host["event"]=="machine" and next(events)==design(t,m,pilot,neutral),"plan",stem)
    initial = defaultdict(dict)
    scores = defaultdict(dict)
    start = last = 0
    seeds = group(t,pilot)
    solo = seeds[:100]
    durations = []
    total_games = total_decisions = 0
    for j,spec in enumerate(commands(t,m,pilot,neutral)):
        arm,args = spec
        r = next(events)
        insist(r["event"]=="run" and r["label"]==f"{stem}-{j}" and r["mask"]==m
               and r["launch_ns"]>last and "uptime_launch_ns" in r,"order",stem,j)
        start = start or r["launch_ns"]
        last = r["exit_ns"]
        g,models,points = validate(r,t,j,spec)
        c,s = g["config"][0],g["summary"][0]
        recipe(c,t,m,args,neutral)
        insist(max(s["peak_footprint"],s["peak_metal"])<8_000_000_000,"memory",stem)
        insist(initial[arm].keys().isdisjoint(models),"repeated seeds",stem,arm)
        initial[arm].update(models)
        scores[arm].update(points)
        total_games += GAMES*len(points)
        total_decisions += s["training_decisions"]
        if arm=="population":
            pop = r,g
        elif arm=="single":
            durations.append(r["process_s"])
    sensor,end = next(events),next(events)
    insist(sensor["event"]=="power" and end["event"]=="machine" and next(events,None) is None,
           "missing or extra events",stem)
    for k in ("sources","binary","system","cpu","ram","compiler"):
        insist(host[k]==end[k],"measurement host changed",stem,k)
    insist(initial["population"]==initial["initial"]==initial["uniform"] and
           set(initial["population"])==set(seeds),"initialization",stem)
    insist(initial["single"]=={s:initial["population"][s] for s in solo},"solo inputs",stem)
    insist(total_decisions==(len(solo)+len(seeds))*1_000_000 and
           total_games==((len(solo)+len(seeds))*len(POINTS)+2*len(seeds))*GAMES,"count",stem)
    for seed in solo:
        for at in POINTS:
            a,b = [stable(scores[k][seed,at]) for k in ("population","single")]
            insist(a==b,"batch divergence",stem,seed,at,[k for k in a if a[k]!=b.get(k)])
    paired_checks = [compare(scores,solo,t,at) for at in BUDGETS]
    pop_run,g = pop
    curve = []
    for idx,at in enumerate(POINTS):
        record = snapshot(scores["population"],seeds,at,GATES[t])
        point = g["point"][idx]
        t1 = g["interval"][idx]["reported_ns"]
        record.update(train_s=point["train_s"],verified_s=(t1-pop_run["launch_ns"])*1e-9)
        curve.append(record)
    cross = next((r for r in curve if r["metrics"]["eval_success"]["mean"]>=GATES[t]),None)
    def control(label):
        return {k:describe([scores[label][s,0][k] for s in seeds]) for k in ("eval_return","eval_success")}
    info = dict(task=t,mask=m,name=stem,factors=enabled(t,m),n=len(seeds),n_solo=len(solo),
                jobs=len(solo)+3,comparisons=len(POINTS)*len(solo),games=total_games,training=total_decisions,
                config=g["config"][0],setup=g["ready"][0],summary=g["summary"][0],
                start=start,end=last,process_s=pop_run["process_s"],single_s=describe(durations),
                energy=measure(sensor["rows"],pop_run),uniform=control("uniform"),initial=control("initial"),
                gate=GATES[t],curve=curve,first_at=cross["at"] if cross else None,
                solo_checks=paired_checks,commit=host["commit"],source=host["sources"],binary=host["binary"],
                sha256=sha256(f.read_bytes()).hexdigest())
    uniform = [scores["uniform"][s,0]["eval_digest"] for s in seeds]
    values = {}
    for at in BUDGETS:
        values[at] = np.array([[scores["population"][s,at]["eval_return"],
                                scores["population"][s,at]["eval_success"],
                                scores["uniform"][s,0]["eval_return"],
                                scores["initial"][s,0]["eval_return"]] for s in seeds])
    return info,uniform,values


def contrast(x,y,t,at):
    seed = 10_300_103+10*t+BUDGETS.index(at)
    matrix = np.column_stack([x[:,:2],y[:,:2],x[:,2:]])
    insist(np.array_equal(x[:,2],y[:,2]),"uniform return",t)
    bounds = paired(matrix,seed)
    a,b,c,d,u,base = matrix.mean(axis=0).tolist()
    absolute = min(b,d)>=GATES[t] and min(a,c)>u
    ratio = bounds["return_ratio"]
    relative = ratio is not None and ratio[0]>=.98 and bounds["success_difference"][0]>=-.02
    return dict(at=at,seed=seed,ci=bounds,ratio=a/c if c>0 else None,difference=b-d,
                vs_initial=a-base,passes=bool(absolute and relative),absolute=absolute,noninferior=relative)


def audit(folder,pilot):
    cells = schedule()
    insist({f.name for f in folder.iterdir()}=={key(*c)+".jsonl.gz" for c in cells},"archive contents")
    summaries,matrices,ref = {},{},{}
    last = 0
    for t,m in cells:
        r,digests,values = check_one(folder,t,m,pilot)
        insist(r["start"]>last,"overlap")
        last = r["end"]
        insist(ref.setdefault(t,digests)==digests,"uniform games changed",t,m)
        summaries[t,m] = r
        matrices[t,m] = values
    rows = []
    for t,m in sorted(summaries):
        r = summaries[t,m]
        r["checks"] = [contrast(matrices[t,m][at],matrices[t,complete(t)][at],t,at) for at in BUDGETS]
        rows.append(r)
    insist(len(rows)==20 and len({r["binary"] for r in rows})==len({r["source"] for r in rows})==1,
           "inconsistent builds or missing cells")
    return dict(rows=rows,pilot=pilot,jobs=sum(r["jobs"] for r in rows),
                comparisons=sum(r["comparisons"] for r in rows),games=sum(r["games"] for r in rows),
                training=sum(r["training"] for r in rows),resamples=RESAMPLES)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--json",type=Path,required=True)
    args = p.parse_args()
    data = audit(args.folder,args.pilot)
    with args.json.open("x") as f:
        json.dump(data,f,sort_keys=True,indent=1,allow_nan=False)
        f.write("\n")
    print("PASS pairing and accounting", {k:v for k,v in data.items() if k!="rows"})

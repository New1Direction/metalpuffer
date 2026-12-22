#!/usr/bin/env python3
"""Recalculate rates, decisions, energy and overlap checks from raw runs."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from campaign import TASKS, read
from meter import measure
from quality import GAMES, GATES, POINTS
from release import STEPS, schedule, design
from validate import insist, io_check


def fingerprint(row):
    blob = {k:v for k,v in row.items() if k not in ("train_s","evaluation_s")}
    return hashlib.sha256(json.dumps(blob,sort_keys=True,allow_nan=False).encode()).digest()


def entry(record,case,hashes):
    label,spec,args = case
    n,task,mode = spec["count"],spec["task"],spec["mode"]
    insist(record["spec"]==spec and record["label"]==label,"order",label)
    insist(record["cmd"]==["./metalpuffer",*map(str,args),"--jsonl","-"],"command",label)
    grouped = io_check(record,dual_clock=spec["study"]!="profile")
    c,s,ready = [grouped[k][0] for k in ("config","summary","ready")]
    profile = mode=="profile"
    kind = "train" if profile else mode
    training = kind=="train"
    steps = 8192 if profile else STEPS
    insist((c["learners"],c["task"],c["mode"],c["profile"],c["envs"])==(n,task,kind,profile,16),
           "geometry",label)
    insist(not c["sequential"] and not ready["prior_steps"] and not ready["prior_updates"],"state")
    insist(c["steps"]==steps and s["samples"]==steps*n and s["peak_footprint"]>0,"budget",label)
    insist(s["training_decisions"]==(steps*n if training else 0),"train count")
    insist(s["environment_decisions"]==(0 if kind=="inference" else steps*n),"env count")
    insist(s["gradient_samples"]==c["epochs"]*s["training_decisions"],"gradient count")
    insist(s["per_learner_sps"]>0 and math.isclose(s["sps"],s["per_learner_sps"]*n),"rate")
    marks = list(POINTS) if mode=="train" else [steps]
    windows = grouped["interval"]
    insist([x["steps"] for x in windows]==marks,"cadence",label)
    initial = grouped["initial"]
    first = args[args.index("--seed")+1]
    insist([x["hyper"]["seed"] for x in initial]==list(range(first,first+n)),"learner keys")
    insist(len({x["weight_digest"] for x in initial})==n,"duplicate init")
    data = dict(**spec,label=label,launch_ns=record["launch_ns"],exit_ns=record["exit_ns"],
                first_seed=first,process_s=record["process_s"],train_s=s["train_s"],eval_s=s["eval_s"],
                compile_s=ready["compile_s"],ready_s=ready["ready_s"],sps=s["sps"],
                samples=s["samples"],per_learner_sps=s["per_learner_sps"],
                footprint=s["peak_footprint"],rss=s["peak_rss"],metal=s["peak_metal"],
                bytes_per_policy=s["peak_footprint"]/n,planned_bytes=c["planned_bytes"],
                optimizer_updates=s["optimizer_updates"],evaluation_decisions=s["evaluation_decisions"],
                commands=s["commands"],environment_decisions=s["environment_decisions"],
                training_decisions=s["training_decisions"],gradient_samples=s["gradient_samples"],
                environments=n*c["envs"],overlaps=0,intervals=windows)
    if "uptime_launch_ns" in record:
        data["uptime_s"] = (record["uptime_exit_ns"]-record["uptime_launch_ns"])*1e-9
        data["monotonic_minus_uptime_s"] = record["process_s"]-data["uptime_s"]
        data["monotonic_minus_internal_s"] = record["process_s"]-s["wall_s"]
    if not training:
        insist(not s["optimizer_updates"] and not s["evaluation_decisions"],"unexpected optimizer")
        return data
    seedset = {"direct":"release","features":"release","large-direct":"large"}.get(
        spec["variant"],spec["variant"])
    policies = grouped["policy"]
    insist(len(policies)==len(marks)*n and len(grouped["point"])==len(marks),"policy count")
    rounds = prev = eval_steps = 0
    for j,at in enumerate(marks):
        rounds += math.ceil((at-prev)/(c["envs"]*c["horizon"]))
        chunk = policies[j*n:(j+1)*n]
        for i,policy in enumerate(chunk):
            insist(policy["learner"]==i and policy["seed"]==first+i and policy["steps"]==at,"seed")
            insist(not policy["faults"] and policy["rollouts"]==rounds and
                   policy["updates"]==rounds*c["epochs"],"updates")
            if not profile:
                insist(policy["eval_episodes"]==GAMES and policy["eval_steps"]>=GAMES,"game count")
                eval_steps += policy["eval_steps"]
            key = seedset,policy["seed"],at
            fp = fingerprint(policy)
            if key in hashes:
                insist(hashes[key]==fp,"inconsistent learner prefix",label,key)
                data["overlaps"] += 1
            else:
                hashes[key] = fp
        prev = at
    insist(eval_steps==s["evaluation_decisions"],"evaluation total")
    insist(s["optimizer_updates"]==n*rounds*c["epochs"],"update total")
    if profile:
        data["profile"] = {x["kernel"]:[x["dispatches"],x["gpu_s"]] for x in grouped["stage"]}
    else:
        insist(math.isclose(s["mean_return"],sum(x["eval_return"] for x in chunk)/n,abs_tol=1e-12)
               and math.isclose(s["success"],sum(x["eval_success"] for x in chunk)/n,abs_tol=1e-12),
               "score")
        data.update(policies_per_min=60*n/s["train_s"],mean_return=s["mean_return"],
                    success=s["success"],solved=sum(x["eval_success"]>=GATES[task] for x in chunk),
                    launch_to_verified_s=(windows[-1]["reported_ns"]-record["launch_ns"])*1e-9,
                    zero=sum(x["eval_success"]==0 for x in chunk))
    return data


def aggregate(rows):
    keys = ("train_s","process_s","eval_s","sps","per_learner_sps","compile_s","ready_s",
            "mean_return","success","solved","launch_to_verified_s","policies_per_min",
            "bytes_per_policy","J_per_M","J_per_solved")
    result = {key:median(r[key] for r in rows) for key in keys if all(key in r for r in rows)}
    result.update(n=len(rows),peak=max(r["footprint"] for r in rows),
                  min_sps=min(r["sps"] for r in rows),max_sps=max(r["sps"] for r in rows),
                  first_process_s=rows[0]["process_s"],first_compile_s=rows[0]["compile_s"],
                  peak_rss=max(r["rss"] for r in rows),peak_metal=max(r["metal"] for r in rows))
    if len(rows)>1:
        result["later_process_s"] = median(x["process_s"] for x in rows[1:])
    if rows[0]["study"] in ("sustained","endurance"):
        last = rows[-10:]
        a,b = (median(r["sps"] for r in group) for group in [last[:5],last[5:]])
        result.update(last10_sps=median(r["sps"] for r in last),last10_train_s=median(r["train_s"] for r in last),
                      last10_verified_s=median(r["launch_to_verified_s"] for r in last),
                      last10_solved=sum(r["solved"] for r in last),last10_worst_train_s=max(r["train_s"] for r in last),
                      last10_min_sps=min(r["sps"] for r in last),last10_max_sps=max(r["sps"] for r in last),
                      within_last10_delta=b/a-1,first10_sps=median(r["sps"] for r in rows[:10]),
                      conditioning_s=(last[0]["launch_ns"]-rows[0]["launch_ns"])*1e-9,
                      elapsed_s=(rows[-1]["exit_ns"]-rows[0]["launch_ns"])*1e-9)
    return result


def process(file):
    rows = iter(read(file))
    host,plan = next(rows),next(rows)
    t,key = plan["task"],plan["study"]
    insist(plan==design(key,t) and host["event"]=="machine","design")
    hashes = {}
    data = []
    prior = 0
    for case in schedule(key,t):
        record = entry(next(rows),case,hashes)
        insist(prior<=record["launch_ns"],"overlapping measurements")
        prior = record["exit_ns"]
        data.append(record)
    power,end = next(rows),next(rows)
    insist(power["event"]=="power" and end["event"]=="machine" and next(rows,None) is None,"extent")
    for name in ("cpu","system","compiler","ram","sources","binary"):
        insist(host[name]==end[name],"environment changed",name)
    groups = defaultdict(list)
    for r in data:
        raw = dict(ok=True,rows=r.pop("intervals"),launch_ns=r["launch_ns"],exit_ns=r["exit_ns"])
        sensor = measure(power["rows"],raw)
        r.update(sensor=sensor)
        if sensor.get("active"):
            r["J_per_M"] = sensor["active"]["J"]*1e6/r["samples"]
        if sensor.get("process") and r.get("solved"):
            r["J_per_solved"] = sensor["process"]["J"]/r["solved"]
        groups[r["variant"],r["mode"],r["count"]].append(r)
    summary = [dict(variant=v,mode=m,count=n,**aggregate(r)) for (v,m,n),r in sorted(groups.items())]
    overlaps = sum(r["overlaps"] for r in data)
    print(f"{TASKS[t]}  {key}  {len(data)} runs  {overlaps} identical overlapping policy records")
    for row in summary:
        if row["count"]==512 and row["mode"]=="train":
            print(f'  {row["variant"]:14} {row["sps"]*1e-6:7.2f}M/s  {row["train_s"]:6.3f}s  '
                  f'{row["success"]:6.2%}  {row["peak"]/1e6:6.1f} MB')
    return dict(study=key,task=t,binary=host["binary"],source=host["sources"],commit=host["commit"],
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),overlaps=overlaps,
                swap=[host["swap"],end["swap"]],summary=summary,rows=data)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files",type=Path,nargs="+")
    p.add_argument("--json",type=Path)
    args = p.parse_args()
    result = [process(file) for file in args.files]
    insist(len({r["source"] for r in result})==len({r["binary"] for r in result})==1,"builds")
    if args.json:
        with args.json.open("x") as f:
            json.dump(result,f,sort_keys=True,indent=1,allow_nan=False)
            print(file=f)

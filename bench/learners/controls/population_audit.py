"""Recompute all measurements, model scores and paired interval decisions."""
import argparse
import json
from pathlib import Path

import numpy as np

from population import (BASE,BUDGETS,E,EPISODES,LIMIT,NAMES,PIN,controls,
                        digest,insist,qualification,schedule,sha)
import analyze
from campaign import read
from learner_stats import RESAMPLES, describe, paired
from quality import GATES


def compare(x,y,before,task,budget,seed=None):
    if seed is None:
        seed = 8_701_001+10*task+(BUDGETS.index(budget) if budget in BUDGETS else 2)
    base = before["uniform"][:,0].mean()
    gate = GATES[task]
    quality = bool(min(x[:,1].mean(),y[:,1].mean())>=gate and min(x[:,0].mean(),y[:,0].mean())>base)
    def direction(a,b):
        matrix = np.column_stack([a,b,before["uniform"][:,0],before["initial"][:,0]])
        ci = paired(matrix,seed)
        ratio = ci["return_ratio"]
        result = "inconclusive"
        if not quality:
            result = "absolute miss"
        elif ratio is not None and ratio[0]>=.98 and ci["success_difference"][0]>=-.02:
            result = "pass"
        return dict(intervals=ci,result=result,
                    ratio=float(a[:,0].mean()/b[:,0].mean()) if b[:,0].mean()>0 else None,
                    difference=float((a[:,1]-b[:,1]).mean()))
    return dict(bootstrap_seed=seed,absolute=quality,goal=gate,
                metal=direction(x,y),matched=direction(y,x))


def starting(folder,job,name=None):
    task,n = job["task"],job["learners"]
    file = folder/(name or f"initial-{task}.npz")
    result = controls(task,job["seed"],n)
    with np.load(file,allow_pickle=False) as a:
        insist(set(a)==set(result),"initialization keys",task)
        for k,v in result.items():
            insist(a[k].shape==v.shape and a[k].dtype==v.dtype and digest(a[k])==digest(v),
                   "control replay",task,k)
    def scores(key):
        r = result[key+"_reward"]
        return np.column_stack([r.mean(axis=1,dtype=float),(r>0).mean(axis=1)])
    return {name:scores(name) for name in ("initial","uniform")}


def stats(x):
    return dict(reward=describe(x[:,0]),wins=describe(x[:,1]),zero=int((x[:,1]==0).sum()),
                perfect=int((x[:,1]==1).sum()))


def details(folder,job,replay):
    result,x,start,end = analyze.load(folder,job,replay)
    name = job["label"]
    rec,sensor = read(folder/(name+".jsonl.gz"))
    d = rec["data"]
    n = job["learners"]
    insist(rec["timeout"]==LIMIT and job["objects"] and not job["warm"],"experiment settings")
    insist(result["clock_ok"] and start<end and result["decisions"]>0,"invalid clock",name)
    insist(result["updates"]==n*job["budget"]//400 and result["envs"]==n*E,"counts",name)
    insist(result["decisions"]==n*job["budget"] and x.shape==(n,2),"budget",name)
    vm = rec["vm"]
    samples = vm["samples"]
    insist(vm["before"]["time"]<=start<end<=vm["after"]["time"] and samples,"memory windows")
    last = start
    for t,level in samples:
        insist(last<=t<=rec["exit_ns"] and 0<level<4,"pressure",name)
        last = t
    insist(vm["after"]["pressure"]<4 and vm["before"]["pressure"]<4,"critical pressure",name)
    result.update(outcomes=stats(x),max_pressure=max(s[1] for s in samples),
                  system_swapouts=vm["after"]["Swapouts"]-vm["before"]["Swapouts"],
                  jobs_sha256=sha(folder/(name+".jsonl.gz")),archive_sha256=rec["archive_sha256"],
                  eval_decisions=rec["eval_decisions"])
    if job["engine"]=="matched":
        insist(d["platform"]=="cpu" and d["backend_env"]=="cpu" and d["navix"]==PIN,
               "wrong JAX backend",name)
        plan = d["packed_logs"]
        insist(plan["version"]==1 and 0<plan["compiler_bytes"]<=4_000_000_000,"memory plan")
        insist(d["export_peak_rss"]>=d["peak_rss"],"peak RSS")
        result.update(compiler_bytes=plan["compiler_bytes"],export_peak_rss=d["export_peak_rss"])
        peak = d["export_peak_rss"]
    else:
        insist(d["platform"]=="Metal" and result["uptime_train_s"] is not None,"Metal clock")
        s = next(r for r in rec["rows"] if r["type"]=="summary")
        result.update(peak_footprint=s["peak_footprint"],peak_metal=s["peak_metal"])
        peak = max(s["peak_metal"],s["peak_footprint"],d["peak_rss"])
    insist(0<peak<8_000_000_000,"memory ceiling")
    return result,x,start,end


def audit(folder,where,replay):
    manifest = json.loads((folder/"plan.json").read_text())
    pilot = manifest["pilot"]
    jobs = list(schedule(pilot))
    insist(manifest["schedule"]==jobs and manifest["navix"]==PIN and manifest["timeout"]==LIMIT,
           "schedule changed")
    insist(manifest["qualification"]==qualification(where),"qualification changed")
    post = json.loads((folder/"end.json").read_text())
    insist(all(post[k]==manifest["host"][k] for k in ("binary","sources")),"build changed")
    expected = {"plan.json","end.json"} | {f"initial-{t}.npz" for t in NAMES}
    expected |= {j["label"]+ext for j in jobs for ext in (".npz",".jsonl.gz")}
    insist(expected=={f.name for f in folder.iterdir()},"missing or additional files",folder)
    starts = {task:starting(folder,next(j for j in jobs if j["task"]==task)) for task in NAMES}
    last = 0
    records = []
    metrics = {}
    for job in jobs:
        r,x,start,end = details(folder,job,replay)
        insist(last<start,"overlap")
        last = end
        records.append(r)
        metrics[job["task"],job["budget"],job["engine"]] = x
        print(job["label"],f'{r["sps"]/1e6:.3f} M/s, {r["success"]:.3%}',flush=True)
    comparisons = []
    for b in ((8000,) if pilot else BUDGETS):
        for t in NAMES:
            met,jax = metrics[t,b,"metal"],metrics[t,b,"matched"]
            result = compare(met,jax,starts[t],t,b)
            comparisons.append(dict(task=t,budget=b,**result))
    n = jobs[0]["learners"]
    return dict(pilot=pilot,learners=n,replicates=RESAMPLES,replay=replay,
                games=n*len(jobs)*EPISODES,control_games=n*len(starts)*2*EPISODES,
                initial={str(t):{k:stats(v) for k,v in s.items()} for t,s in starts.items()},
                records=records,paired=comparisons)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--qualification",type=Path,default=BASE/"raw/matched-memory")
    p.add_argument("--replay",action="store_true")
    p.add_argument("--json",type=Path)
    args = p.parse_args()
    results = audit(args.folder,args.qualification,args.replay)
    if args.json:
        with args.json.open("x") as f:
            print(json.dumps(results,sort_keys=True,allow_nan=False),file=f)
    print("PASS",len(results["records"]),"runs,",results["games"],"trained games,",
          results["control_games"],"control games, replay",args.replay)

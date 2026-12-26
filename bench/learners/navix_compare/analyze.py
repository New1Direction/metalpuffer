#!/usr/bin/env python3
"""Validate archives, recompute slot counts and estimate paired CPU scores."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np
from bridge import E, T, PASSES, EPISODES, Engine, digest, architecture
from launch import jobs, command, sha, HERE, PIN
sys.path.insert(0,str(HERE.parent))
from campaign import TASKS, read
from quality import GATES
from validate import insist, io_check
from learner_stats import describe, RESAMPLES
from meter import integrate


def fnv(a):
    value = 14695981039346656037
    for c in a.tobytes():
        value = ((value^c)*1099511628211)&0xffffffffffffffff
    return f"{value:016x}"


def jax_check(d,a,job):
    n = job["learners"]
    stock = job["engine"]=="stock"
    config = d["config"]
    m = architecture(job["task"],job.get("objects",False))
    insist(d.get("object_features",False)==m.objects,"inputs")
    expected = dict(num_envs=E,num_steps=128 if stock else T,
                    num_epochs=1 if stock else PASSES,num_minibatches=8 if stock else 1,
                    gae_lambda=.95,clip_eps=.2,ent_coef=m.entropy,vf_coef=m.vf,max_grad_norm=.5,
                    anneal_lr=True,normalise_advantage=m.normalize,clip_value_loss=True,
                    lr=.00025 if stock else m.lr,budget=job["budget"])
    insist(all(config[k]==v for k,v in expected.items()),"JAX config")
    insist(d["navix"]==PIN and d["engine"]==job["engine"] and d["task"]==job["task"],"NAVIX pin")
    horizon = config["num_steps"]
    rollouts = job["budget"]//(E*horizon)
    shape = (n,rollouts,horizon,E)
    insist(d["mask_shape"]==list(shape),"rollout shape")
    mask = np.unpackbits(a["done_bits"]).astype(bool).reshape(shape)
    insist(digest(mask)==d["done_sha256"],"mask")
    insist(np.array_equal(mask.sum(axis=(2,3)),a["completed"]),"episode mask")
    insist(np.array_equal(mask.sum(axis=(1,2,3)),d["episodes"]),"episode records")
    insist(np.array_equal(a["return_sum"].sum(axis=1),d["return_sum"]),"return records")
    skip = mask.reshape(n,-1,E)[:,:-1].sum(axis=(1,2)) if stock else np.zeros(n,np.int64)
    slots = rollouts*horizon*E
    insist(d["slots_per_learner"]==slots and d["reset_slots"]==skip.tolist(),"reset accounting")
    insist(d["decisions"]==(slots-skip).tolist(),"agent decisions")
    insist(d["optimizer_updates"]==rollouts*config["num_epochs"]*config["num_minibatches"]*n,
           "optimizer accounting")
    if job["warm"]:
        insist(d["warm_match"] and d["warm_train_s"]>0,"compiled replay")
    if not stock:
        insist(d["gamma"]==1 and d["stored_parameters"]==m.params and
               d["precision"]=="highest","matched PPO")
        insist(d["parameter_sha256"]==[digest(a["weights"])],"JAX export")


def check_model(run,a,job,replay):
    d = run["data"]
    n = job["learners"]
    insist(d["decisions"]==[job["budget"]]*n and
           d["optimizer_updates"]==PASSES*d["steps"]//(T*E),"training budget")
    w = a["weights"]
    m = architecture(job["task"],job.get("objects",False))
    insist(w.shape==(n,m.params) and w.dtype==np.float32,"FP32 model")
    insist(digest(w)==run["weight_sha256"],"model hash")
    insist(len(set(map(digest,w)))==n,"duplicate models")
    if job["engine"]=="metal":
        g = io_check(run,dual_clock=True)
        s = g["summary"][0]
        insist(s["train_s"]==d["train_s"] and s["optimizer_updates"]==d["optimizer_updates"]
               and s["training_decisions"]==d["steps"],"Metal totals")
        insist([x["weight_digest"] for x in g["policy"]]==[fnv(row) for row in w],"Metal export")
        init = Engine(job["task"],m.objects).weights(d["seeds"])
        insist([x["weight_digest"] for x in g["initial"]]==[fnv(row) for row in init],"Metal init")
    if replay:
        for key,values in Engine(job["task"],m.objects).games(d["seeds"],w).items():
            insist(np.array_equal(values,a[key]),"CPU episode mismatch",key)
    for k in ("steps","reward","flags"):
        insist(a[k].shape==(n,EPISODES),"evaluation count")
    insist((a["steps"]>0).all() and a["steps"].sum()==run["eval_decisions"],"eval steps")
    insist(np.isin(a["flags"],[1,2,3]).all() and np.abs(a["reward"]).max()<=1,"eval range")
    returns = a["reward"].astype(np.float64).mean(axis=1)
    rates = (a["reward"]>0).mean(axis=1)
    insist(math.isclose(float(returns.mean()),run["mean_return"],abs_tol=1e-12) and
           math.isclose(float(rates.mean()),run["success"],abs_tol=1e-12),"summary")
    return np.column_stack([returns,rates])


def load(folder,job,replay):
    label = job["label"]
    run,sensor = read(folder/(label+".jsonl.gz"))
    insist(run["job"]==job and run["ok"] and run["rc"]==0 and run["cmd"]==command(job),label)
    n,task,mode = job["learners"],job["task"],job["engine"]
    d = run["data"]
    start,finish = d["train_start_ns"],d["train_end_ns"]
    insist(run["launch_ns"]<=start<finish<=run["exit_ns"],"interval")
    insist(math.isclose(run["process_s"],(run["exit_ns"]-run["launch_ns"])*1e-9),"clock")
    # The original campaign compared steady_clock to CLOCK_MONOTONIC.
    # Preserve that check when replaying its evidence. Later Metal runs
    # also capture an unadjusted uptime bracket at exactly this boundary.
    measured = (finish-start)*1e-9
    raw_elapsed = None
    if mode=="metal":
        window, = [r for r in run["rows"] if r["type"]=="interval"]
        insist(start==window["from_ns"] and finish==window["done_ns"],"training endpoints")
        if "uptime_from_ns" in window or "uptime_done_ns" in window:
            a0,a1 = window["uptime_from_ns"],window["uptime_done_ns"]
            insist(run["uptime_launch_ns"]<=a0<a1<=run["uptime_exit_ns"],"uptime containment")
            raw_elapsed = (a1-a0)*1e-9
    target = measured if raw_elapsed is None else raw_elapsed
    clock_ok = math.isclose(d["train_s"],target,abs_tol=.001)
    insist(d["steps"]==sum(d["decisions"])>0 and d["envs"]==E*n,"decision count")
    file = folder/(label+".npz")
    insist(sha(file)==run["archive_sha256"],"checksum",file.name)
    with np.load(file,allow_pickle=False) as archive:
        a = dict(archive)
    insist(all(np.isfinite(x).all() for x in a.values()),"nonfinite")
    insist(a["seeds"].tolist()==d["seeds"]==list(range(job["seed"],job["seed"]+n)),"seeds")
    if mode!="metal":
        jax_check(d,a,job)
    end = run.get("verified_ns",run["exit_ns"])
    insist(end>=run["exit_ns"] and sensor["event"]=="power","missing endpoint")
    energy = integrate(sensor["rows"],[(run["launch_ns"],end)])
    active = integrate(sensor["rows"],[(start,finish)])
    e = [v[2] for v in sensor["rows"] if start<=v[0]<=finish]
    result = dict(label=label,n=n,platform=d["platform"],envs=E*n,train_s=d["train_s"],
                  clock_ok=clock_ok,task=task,mode=mode,monotonic_train_s=measured,uptime_train_s=raw_elapsed,
                  clock_error_ms=(target-d["train_s"])*1e3,
                  decisions=d["steps"],updates=d["optimizer_updates"],peak_rss=d["peak_rss"],
                  bytes_per_learner=d["peak_rss"]/n,compile_s=d["compile_s"],
                  launch_to_train_end_s=(finish-run["launch_ns"])*1e-9,
                  launch_to_exit_s=run["process_s"],sps=d["steps"]/d["train_s"],
                  per_learner_sps=d["steps"]/d["train_s"]/n,policies_per_min=60*n/d["train_s"],
                  slots=n*d["slots_per_learner"],peak_thermal=max(e) if e else None,
                  training_energy=active,process_energy=energy)
    if "warm_train_s" in d:
        result.update(warm_train_s=d["warm_train_s"])
    metrics = None
    if mode=="stock":
        total = sum(d["episodes"])
        result.update(completed=total,train_return=sum(d["return_sum"])/total if total else None)
    else:
        metrics = check_model(run,a,job,replay)
        insist(math.isclose(run["through_score_s"],(end-run["launch_ns"])*1e-9),"verified clock")
        reached = int((metrics[:,1]>=GATES[task]).sum())
        result.update(mean_return=run["mean_return"],success=run["success"],goal=GATES[task],
                      solved=reached,through_score_s=run["through_score_s"],eval_s=run["eval_s"],
                      J_per_solved=energy["J"]/reached if energy and reached else None,
                      target_s=run["through_score_s"] if run["success"]>=GATES[task] else None)
    return result,metrics,run["launch_ns"],end


def paired(x,y,task):
    insist(x.shape==y.shape,"unpaired")
    samples = np.random.default_rng(612701+task).integers(len(x),size=(RESAMPLES,len(x)))
    difference = x-y
    means = difference[samples].mean(axis=1)
    ci = np.quantile(means,[.025,.975],axis=0)
    return {key:dict(metal=describe(x[:,i]),matched=describe(y[:,i]),
                     delta=float(difference[:,i].mean()),interval=ci[:,i].tolist())
            for i,key in enumerate(("return","success"))}


def audit(folder,replay,partial):
    plan = json.loads((folder/"plan.json").read_text())
    suite = plan["suite"]
    insist(suite in ("pilot","study","objects-pilot","objects") and plan["navix"]==PIN,"suite")
    schedule = list(jobs(suite))
    if partial:
        selected = {j["label"] for j in plan["schedule"]}
        schedule = [job for job in schedule if job["label"] in selected]
    insist(schedule==plan["schedule"] and schedule,"design")
    metrics = defaultdict(dict)
    records = []
    last = 0
    for job in schedule:
        item,x,start,end = load(folder,job,replay)
        insist(start>=last,"overlap")
        last = end
        records.append(item)
        if x is not None:
            k = job["task"],job["budget"],job["engine"]
            metrics[k][job["block"]] = x
        print(f'{job["label"]:44} {item["decisions"]:9}  {item["sps"]/1e6:6.2f}M/s',flush=True)
    pairs = []
    for task,budget in sorted({key[:2] for key in metrics}):
        a,b = (metrics.get((task,budget,name)) for name in ["metal","matched"])
        if not a or not b:
            insist(partial,"missing side")
            continue
        insist(a.keys()==b.keys(),"unpaired blocks")
        x,y = [np.vstack([data[key] for key in sorted(data)]) for data in [a,b]]
        pairs.append(dict(task=task,budget=budget,n=len(x),**paired(x,y,task)))
    failures = [x["label"] for x in records if not x["clock_ok"]]
    return dict(suite=suite,partial=partial,replayed=replay,records=records,paired=pairs,
                timing_failures=failures)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--replay",action="store_true",help="re-evaluate every policy and compare all episodes")
    p.add_argument("--partial",action="store_true",help="audit a deliberately limited selection")
    p.add_argument("--json",type=Path)
    args = p.parse_args()
    result = audit(args.folder,args.replay,args.partial)
    if args.json:
        with args.json.open("x") as f:
            json.dump(result,f,sort_keys=True,indent=1,allow_nan=False)
            print(file=f)
    if result["timing_failures"]:
        sys.exit("Failed 1 ms training duration check for "+str(result["timing_failures"]))
    print("PASS",len(result["records"]),"runs,",len(result["paired"]),"matched comparisons")

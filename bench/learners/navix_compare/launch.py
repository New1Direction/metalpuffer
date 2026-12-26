#!/usr/bin/env python3
"""Predefined cross-engine experiments. One attempt per cell, no substitution."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
from bridge import HERE, PIN, E, T, PASSES, NAMES, Engine, digest, metal_options, architecture
sys.path.insert(0,str(HERE.parent))
from campaign import ROOT, TASKS, emit, output, metadata
from validate import insist, io_check
from meter import PowerLog


def ns():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


def sha(filename):
    return hashlib.sha256(filename.read_bytes()).hexdigest()


def jobs(suite):
    objects = suite in ("objects","objects-pilot")
    pilot = suite in ("pilot","objects-pilot")
    budgets = (8000,) if pilot else (100_000,1_000_000)
    blocks = list(itertools.product(list(NAMES),budgets,[0] if pilot else [0,1]))
    rng = random.Random(622355)
    rng.shuffle(blocks)
    orders = list(itertools.product(list(NAMES),budgets))
    rng.shuffle(orders)
    for task,budget,block in blocks:
        count = 2 if pilot else 16
        seed = 6_020_001+100*task if pilot else 6_100_001+10000*task+block*count
        if objects:
            seed = 6_260_001+100*task if pilot else 6_300_001+10000*task+block*count
        pair = ["metal","matched"]
        phase = orders.index((task,budget))
        if (phase+block)%2:
            pair.reverse()
        if block==0 and not objects:
            pair.insert(phase%3,"stock")
        for engine in pair:
            item = dict(task=task,budget=budget,engine=engine,learners=count,seed=seed,
                       block=block,warm=pilot and engine!="metal",
                       label=f"{TASKS[task]}-{budget}-{block}-{engine}")
            if objects:
                item["objects"] = True
            yield item


def command(job):
    mode,n,first = job["engine"],job["learners"],job["seed"]
    if mode=="metal":
        options = metal_options(job["task"],range(first,first+n),job["budget"],job.get("objects",False))
        return ["./metalpuffer",*map(str,options),"--save-dir","STORE","--jsonl","-"]
    return ["python",str((HERE/"worker.py").relative_to(ROOT)),mode,str(job["task"]),str(n),
            str(first),str(job["budget"]),"STORE"]+(
                ["--warm"] if job["warm"] else [])+(["--objects"] if job.get("objects") else [])+(
                ["--packed"] if job.get("packed") else [])


def checkpoint(folder,seed,task,budget,m):
    f = folder/f"seed-{seed}.ckpt"
    with f.open("rb") as fp:
        if fp.read(8)!=b"MPIL001\0":
            raise ValueError("Unknown checkpoint")
        spec = np.fromfile(fp,dtype="<i4",count=12)
        flags,view,encoder = (24,0,2) if m.objects else (16,1,0)
        insist(spec.tolist()==[task,E,m.hidden,m.layers,flags,T,PASSES,1,view,encoder,budget,m.params],"format")
        fp.seek(64)
        insist(np.fromfile(fp,dtype="<u4",count=1).item()==seed,"seed")
        fp.seek(64+64+80)  # Snapshot, Hyper, Stats
        return np.fromfile(fp,dtype="<f4",count=m.params)


def metal_info(job,record,store,seeds):
    g = io_check(record,dual_clock=True)
    config,summary,ready,window = [g[k][0] for k in ("config","summary","ready","interval")]
    n,budget = len(seeds),job["budget"]
    m = architecture(job["task"], job.get("objects",False))
    insist(config["storage_parameters"]==m.params and not config["fp16"] and
           config["refresh_gae"] and config["inputs"]==m.inputs and
           bool(config["item_memory"])==m.objects,"architecture")
    insist(len(g["interval"])==1 and summary["evaluation_decisions"]==0,"unexpected eval")
    insist(record["uptime_launch_ns"]<=window["uptime_from_ns"]<window["uptime_done_ns"]
           <=record["uptime_exit_ns"],"raw uptime bracket")
    insist([r["seed"] for r in g["policy"]]==seeds,"output order")
    insist(all(r["steps"]==budget for r in g["policy"]),"counts")
    matrix = np.stack([checkpoint(store,seed,job["task"],budget,m) for seed in seeds])
    return dict(steps=summary["training_decisions"],decisions=[budget]*n,
                slots_per_learner=budget,optimizer_updates=summary["optimizer_updates"],
                platform="Metal",seeds=seeds,envs=n*E,compile_s=ready["compile_s"],
                peak_rss=summary["peak_rss"],train_s=summary["train_s"],
                train_start_ns=window["from_ns"],train_end_ns=window["done_ns"]),dict(
                    weights=matrix,seeds=np.array(seeds,np.uint32))


def assemble(job,record,store,proc):
    n,task = job["learners"],job["task"]
    seeds = list(range(job["seed"],job["seed"]+n))
    if job["engine"]=="metal":
        record["rows"] = [json.loads(line) for line in proc.stdout.splitlines()]
        data,payload = metal_info(job,record,store,seeds)
    else:
        data = json.loads(proc.stdout)
        insist(data["navix"]==PIN and data["engine"]==job["engine"],"pin")
        insist(data["task"]==task and data["budget"]==job["budget"],"experiment")
        with np.load(store,allow_pickle=False) as archive:
            payload = {name:archive[name] for name in archive}
    insist(seeds==data["seeds"]==payload["seeds"].tolist(),"learner keys")
    insist(record["launch_ns"]<=data["train_start_ns"]<data["train_end_ns"]<=record["exit_ns"],
           "unexpected clock origin")
    record["data"] = data
    if job["engine"]!="stock":
        insist(data["steps"]==job["budget"]*n and data["decisions"]==[job["budget"]]*n,"steps")
        insist(data["optimizer_updates"]==PASSES*data["steps"]//(E*T),"optimizer")
        start = ns()
        result = Engine(task,job.get("objects",False)).games(seeds,payload["weights"])
        finish = ns()
        payload.update(result)
        record.update(verified_ns=finish,eval_s=(finish-start)*1e-9,
                      through_score_s=(finish-record["launch_ns"])*1e-9,
                      eval_decisions=int(result["steps"].sum()),weight_sha256=digest(payload["weights"]),
                      mean_return=float(result["reward"].mean(dtype=np.float64)),
                      success=float((result["reward"]>0).mean()))
    return payload


def trial(job,destination,timeout,*,runner=subprocess.run):
    cmd = command(job)
    record = dict(event="run",job=job,cmd=cmd,ok=False,label=job["label"],timeout=timeout)
    with tempfile.TemporaryDirectory() as tmp:
        store = Path(tmp)/"store"
        argv = [str(store) if x=="STORE" else x for x in cmd]
        if argv[0]=="python":
            argv[0] = sys.executable
        proc = None
        try:
            record["uptime_clock"] = time.get_clock_info("perf_counter").implementation
            record["uptime_launch_ns"] = time.perf_counter_ns()
            record["launch_ns"] = ns()
            proc = runner(argv,cwd=ROOT,capture_output=True,text=True,timeout=timeout)
            record["exit_ns"] = ns()
            record["uptime_exit_ns"] = time.perf_counter_ns()
            record.update(rc=proc.returncode,ok=proc.returncode==0,
                          process_s=(record["exit_ns"]-record["launch_ns"])*1e-9)
            if proc.stderr:
                record["stderr"] = proc.stderr.replace(str(Path.home()),"~")
            insist(proc.returncode==0,"trainer failed",proc.returncode)
            payload = assemble(job,record,store,proc)
            archive = destination/(job["label"]+".npz")
            with archive.open("xb") as fp:
                np.savez_compressed(fp,**payload)
            record["archive_sha256"] = sha(archive)
        except Exception as exc:
            record.update(ok=False,failure=traceback.format_exc().replace(str(Path.home()),"~"))
            if proc:
                record["stdout"] = proc.stdout
            if isinstance(exc,subprocess.TimeoutExpired):
                record["partial"] = (exc.stdout or b"").decode(errors="replace")
    return record


def provenance(include_native):
    folders = [HERE,ROOT/"envs/minigrid"]
    files = [x for folder in folders for x in folder.iterdir()
             if x.suffix in (".py",".cpp",".h",".sh",".txt") or x.name=="PLAN.md"]
    files.extend([HERE/"build/minigrid.so",ROOT/"src/learners/types.h"])
    files += [HERE/"build/objects.so",HERE.parent/"controls/objects.hpp",HERE.parent/"controls/PLAN.md"]
    host = metadata() if include_native else dict(system=platform.platform(),cpu=platform.machine())
    return dict(host=host,navix=PIN,files={str(p.relative_to(ROOT)):sha(p) for p in files},
                python=sys.version,platforms=os.getenv("JAX_PLATFORMS"))


def main(args):
    schedule = [j for j in jobs(args.suite) if j["task"] in args.tasks and j["engine"] in args.engines]
    insist(schedule,"empty plan")
    args.dest.mkdir(parents=True)
    manifest = dict(suite=args.suite,schedule=schedule,timeout=args.timeout,power=args.power,
                    **provenance("metal" in args.engines))
    with (args.dest/"plan.json").open("x") as f:
        json.dump(manifest,f,sort_keys=True,indent=2)
        f.write("\n")
    failures = 0
    for i,job in enumerate(schedule):
        with output(args.dest/(job["label"]+".jsonl.gz")) as f:
            with PowerLog(f,args.power):
                r = trial(job,args.dest,args.timeout)
                emit(f,r)
        if r["ok"]:
            d = r["data"]
            result = f'{d["steps"]} decisions in {d["train_s"]:.5f}s'
            if "mean_return" in r:
                result += f'  CPU {r["mean_return"]:.4f}  {r["success"]:.3%}'
        else:
            result = "FAILED "+r.get("stderr",r["failure"])[-600:]
            failures += 1
        print(f'{i+1}/{len(schedule)}',job["label"],result,flush=True)
    return int(failures>0)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite",choices=("pilot","study","objects-pilot","objects"))
    parser.add_argument("dest",type=Path)
    parser.add_argument("--engines",nargs="+",choices=("matched","stock","metal"),
                        default=("matched","stock","metal"))
    parser.add_argument("--tasks",type=int,nargs="+",choices=NAMES,default=list(NAMES))
    parser.add_argument("--power",action="store_true")
    parser.add_argument("--timeout",type=int,default=1800)
    sys.exit(main(parser.parse_args()))

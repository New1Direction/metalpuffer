"""Counterbalanced independent-Protein screen for RedBlueDoors."""
import argparse
from collections import defaultdict
from hashlib import sha256
from io import StringIO
from itertools import product
import json
import math
from pathlib import Path
import random
from statistics import mean,median
import struct
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from campaign import TASKS, emit, metadata, output, read, run
from meter import PowerLog
from quality import GAMES,GATES,N,POINTS,MARKS,FILE,flags
from validate import insist,validate

TASK = 14
GOAL = GATES[TASK]
GRID = list(product((.004,.006,.008,.010),(.02,.04,.08,.12),(16,32)))
BASE = GRID.index((.008,.04,32))
PIN = "45494c966dee9248c5b85097907136be60d6afc01832303fe4b0b951421b0f95"
COLUMNS = "seed optimizer decay normalize lr entropy clip gamma gae_lambda vf max_norm weight_decay beta1 beta2 epsilon momentum".split()
SHARED = "steps weight_digest eval_digest eval_return eval_success entropy grad_norm updates train_episodes faults".split()


def order(pilot):
    offsets = [0] if pilot else list(range(len(GRID)))
    random.Random(15_001_107).shuffle(offsets)
    return offsets


def settings(i):
    lr,entropy,width = GRID[i]
    return dict(width=width,lr=lr,entropy=entropy)


def recipe(i,seed,n):
    raw = FILE.read_bytes()
    insist(sha256(raw).hexdigest()==PIN,"registered options changed")
    cmd = flags(json.loads(raw),TASK,seed,n)
    lr,entropy,width = GRID[i]
    for field,value in (("--lr",lr),("--entropy",entropy),("--hidden",width)):
        pos = cmd.index(field)+1
        if i==BASE:
            insist(cmd[pos]==value,"wrong reference")
        cmd[pos] = value
    return cmd


def key(pilot,offset,slot):
    return 15_000_001+10_000*pilot+(slot+offset)%N


def fields(seed,i):
    lr,ent,_ = GRID[i]
    return [seed,"adamw",1,1,lr,ent,.2,.99,.95,.5,.5,0,.9,.999,1e-5,.95]


def csv(pilot,j):
    return "".join(",".join(map(str,fields(key(pilot,j,i),i%len(GRID))))+"\n" for i in range(N))


def cmd(pilot):
    return recipe(BASE,key(pilot,0,0),N)+MARKS+[
        "--parallel-sweep","--sweep-widths","16,32","--hyper-file","$GRID"]


def plan(pilot):
    return dict(event="design",pilot=pilot,grid=[settings(i) for i in range(len(GRID))],
                pin=PIN,base=BASE,seeds=[key(pilot,0,i) for i in range(N)],offsets=order(pilot),
                solo=len(GRID) if pilot else 0,timeout=360)


def collect(file,pilot,power):
    with output(file) as f:
        emit(f,metadata())
        emit(f,plan(pilot))
        with PowerLog(f,power),tempfile.TemporaryDirectory() as tmp:
            for j in order(pilot):
                grid = Path(tmp)/"options.csv"
                data = csv(pilot,j).encode()
                grid.write_bytes(data)
                args = cmd(pilot)
                captured = StringIO()
                r = run(captured,f"screen-{j}",args[:-1]+[str(grid)],timeout=360,dual_clock=True,
                        extra=dict(offset=j,grid_sha256=sha256(data).hexdigest()))
                r["cmd"] = ["$GRID" if v==str(grid) else v for v in r["cmd"]]
                emit(f,r)
                insist(r["ok"],"screen failed",j)
            if pilot:
                for i in range(len(GRID)):
                    r = run(f,f"solo-{i}",recipe(i,key(True,0,i),1)+MARKS,timeout=360,dual_clock=True,
                            extra=dict(sequence=i,task=TASK,arm="single"))
                    insist(r["ok"],"pilot solo failed",i)
        emit(f,metadata())


def fp32(x):
    return struct.pack("<f",x)


def inspect(r,pilot,j):
    insist(r["ok"] and not r["rc"] and r["label"]==f"screen-{j}" and r["offset"]==j,
           "run order")
    insist(r["cmd"]==["./metalpuffer",*map(str,cmd(pilot)),"--jsonl","-"] and
           r["grid_sha256"]==sha256(csv(pilot,j).encode()).hexdigest(),"command")
    rows = defaultdict(list)
    for v in r["rows"]:
        rows[v["type"]].append(v)
        insist(all(math.isfinite(x) for x in v.values() if isinstance(x,float)),"nonfinite")
    k, = rows["search"]
    s, = rows["summary"]
    insist(k["strategy"]==s["strategy"]=="independent" and not k["transfer_enabled"]
           and k["groups"]==2 and k["learners"]==N and k["rounds"]==len(POINTS),"search mode")
    insist(not rows["failure"] and not rows["lineage"] and not s["faults"],"fault or transfer")
    insist([x["hidden"] for x in rows["config"]]==[16,32],"shapes")
    for c in rows["config"]:
        insist(c["task"]==TASK and c["learners"]==N//2 and c["steps"]==POINTS[-1] and
               c["envs"]==16 and c["fp16"] and c["epochs"]==2 and c["minibatches"]==1 and
               c["episodes"]==GAMES and c["layers"]==1 and c["horizon"]==64 and
               c["interaction_init"] and c["zero_value_head"] and c["encoder"]==2,"model")
    elapsed = (r["uptime_exit_ns"]-r["uptime_launch_ns"])/1e9
    insist(elapsed>=s["wall_s"]>=s["train_s"]>0 and r["exit_ns"]>r["launch_ns"] and
           math.isclose((r["exit_ns"]-r["launch_ns"])/1e9,r["process_s"]),"clock")
    insist(0<s["peak_footprint"]<8e9 and 0<k["planned_bytes"]<7.5e9,"footprint")
    insist(s["training_decisions"]==N*POINTS[-1] and s["gradient_samples"]==2*N*POINTS[-1] and
           math.isclose(s["sps"]*s["train_s"],s["training_decisions"]),"work")
    insist(len(rows["trial"])==N*len(POINTS) and len(rows["ranking"])==len(POINTS),"points")
    previous = updates = 0
    trials = {}
    for ix,at in enumerate(POINTS):
        updates += 2*math.ceil((at-previous)/(16*64))
        previous = at
        ranked = rows["ranking"][ix]
        insist(ranked["active"]==N and ranked["steps"]==at and ranked["round"]==ix,"ranking")
        values = rows["trial"][ix*N:(ix+1)*N]
        insist({p["trial"] for p in values}==set(range(N)),"slots")
        insist(len({p["weight_digest"] for p in values})==N,"repeated trained weights")
        for p in values:
            i = p["trial"]
            index = i%len(GRID)
            seed = key(pilot,j,i)
            h = p["hyper"]
            insist(p["group"]==i%2 and p["steps"]==at and p["round"]==ix and
                   p["updates"]==updates and p["train_s"]==ranked["train_s"],"mixed-shape trial")
            insist(not p["faults"] and 0<=p["eval_success"]<=1 and 0<=p["eval_return"]<=1,"outcome")
            for name,value in zip(COLUMNS,fields(seed,index),strict=True):
                actual = h[name]
                insist((fp32(actual)==fp32(value) if isinstance(value,float) else actual==value),
                       "wrong hyperparameter",name,actual,value)
            trials[index,seed,at] = p
    insist(s["optimizer_updates"]==N*updates and s["optimizer_dispatches"]==2*updates,"updates")
    insist(math.isclose(s["success"],mean(p["eval_success"] for p in values),abs_tol=1e-10)
           and math.isclose(s["mean_return"],mean(p["eval_return"] for p in values),abs_tol=1e-7),"summary")
    return trials,s


def describe(rows):
    win = [p["eval_success"] for p in rows]
    values = [p["eval_return"] for p in rows]
    return dict(success=mean(win),reward=mean(values),miss=sum(w<GOAL for w in win),
                zero=win.count(0),bottom=mean(sorted(values)[:math.ceil(len(values)/10)]))


def select(rows):
    baseline = rows[BASE]
    def eligible(x):
        return x["final"]["miss"]<baseline["final"]["miss"] and all(
            x[k]["success"]>=max(GOAL,baseline[k]["success"]-.02) and
            x[k]["reward"]>=baseline[k]["reward"]*.98 for k in ("early","final"))
    def goal(x):
        r = x["final"]
        return (r["miss"],r["zero"],-r["bottom"],-r["reward"],x["id"])
    for r in rows:
        r["eligible"] = eligible(r)
    candidates = [r for r in rows if r["eligible"]]
    return min(candidates,key=goal)["id"] if candidates else None


def audit(file,pilot):
    records = iter(read(file))
    host = next(records)
    insist(next(records)==plan(pilot),"frozen design")
    pairs = {}
    total = matches = last = 0
    seconds = []
    for j in order(pilot):
        rec = next(records)
        trials,s = inspect(rec,pilot,j)
        insist(rec["launch_ns"]>last,"overlap")
        last = rec["exit_ns"]
        total += s["training_decisions"]
        seconds.append(s["train_s"])
        for uid,row in trials.items():
            insist(uid not in pairs,"duplicate assignment")
            if pilot or uid[-1] in (100_000,POINTS[-1]):
                pairs[uid] = row
    if pilot:
        for i in range(len(GRID)):
            seed = key(True,0,i)
            rec = next(records)
            insist(rec["launch_ns"]>last and rec["label"]==f"solo-{i}","order")
            last = rec["exit_ns"]
            _,models,policies = validate(rec,TASK,i,("single",recipe(i,seed,1)+MARKS))
            for at in POINTS:
                p = pairs[i,seed,at]
                insist(p["hyper"]==models[seed][0],"hyper mismatch",i)
                for k in SHARED:
                    insist(p[k]==policies[seed,at][k],"solo mismatch",k,i,at)
                matches += 1
        insist(matches==len(GRID)*len(POINTS),"pilot")
    power,end = next(records),next(records)
    insist(next(records,None) is None and power["event"]=="power" and
           host["event"]==end["event"]=="machine","termination")
    for k in ("system","cpu","ram","compiler","sources","binary"):
        insist(host[k]==end[k],"source changed")
    def cohort(i,at):
        eligible = [key(pilot,0,l) for l in range(N) if not pilot or l%len(GRID)==i]
        return describe([pairs[i,seed,at] for seed in eligible])
    grid = [dict(id=i,**settings(i),early=cohort(i,100_000),final=cohort(i,POINTS[-1]))
            for i in range(len(GRID))]
    return dict(pilot=pilot,base=BASE,grid=grid,selected=None if pilot else select(grid),
                matches=matches,decisions=total,seconds=seconds,median_s=median(seconds),
                sha256=sha256(file.read_bytes()).hexdigest(),source=host["sources"],binary=host["binary"])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("collect","audit","csv"))
    cli.add_argument("file",type=Path)
    cli.add_argument("--pilot",action="store_true")
    cli.add_argument("--power",action="store_true")
    cli.add_argument("--offset",type=int,choices=range(32),default=0)
    cli.add_argument("--json",type=Path)
    args = cli.parse_args()
    if args.mode=="csv":
        with args.file.open("x") as f:
            f.write(csv(args.pilot,args.offset))
    elif args.mode=="collect":
        collect(args.file,args.pilot,args.power)
    else:
        data = audit(args.file,args.pilot)
        if args.json:
            with args.json.open("x") as f:
                print(json.dumps(data,sort_keys=True,allow_nan=False,indent=1),file=f)
        print("PASS",data["matches"],"pilot comparisons,",data["decisions"],"sweep decisions")
        for m in (BASE,data["selected"]):
            if m is not None:
                print(m,json.dumps(data["grid"][m],sort_keys=True))

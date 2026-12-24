"""Fixed paired confirmation for one development-selected Protein candidate."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median

from screen import (BASE, GRID, TASK, N, POINTS, GAMES, MARKS, GOAL, PowerLog, audit as screen,
                    emit, metadata, output, read, run, validate, insist, recipe, settings)

BLOCKS = range(10)
ROLES = ("original","selected")
BUDGETS = (100_000,1_000_000)


def selected(root):
    pilot = screen(root/"pilot.jsonl.gz",True)
    grid = screen(root/"screen.jsonl.gz",False)
    index = grid["selected"]
    insist(index is not None and index!=BASE,"no alternative selected")
    insist((pilot["source"],pilot["binary"])==(grid["source"],grid["binary"]),"mixed screen builds")
    return dict(index=index,selected=settings(index),original=settings(BASE),pilot=pilot["sha256"],
                screen=grid["sha256"],source=grid["source"],binary=grid["binary"])


def block_seeds(block):
    start = 15_100_001+block*N
    return range(start,start+N)


def jobs(block,index):
    slots = block_seeds(block)
    singles = []
    pair = []
    for arm,m in zip(ROLES,(BASE,index),strict=True):
        common = recipe(m,slots.start,N)
        yield arm,"uniform",common+["--mode","eval","--random-policy"]
        yield arm,"initial",common+["--mode","eval"]
        pair.append((arm,"population",common+MARKS))
        if block==0:
            singles.extend((arm,"single",recipe(m,seed,1)+MARKS) for seed in slots)
    yield from pair[::(-1 if block%2 else 1)]
    random.Random(15_111_607).shuffle(singles)
    yield from singles


def plan(selection,block):
    return dict(event="design",selection=selection,block=block,timeout=360,gate=GOAL,episodes=GAMES,
                jobs=[[role,arm,cmd[cmd.index("--seed")+1]]
                      for role,arm,cmd in jobs(block,selection["index"])])


def name(block):
    return f"block-{block:02d}.jsonl.gz"


def collect(root,power):
    choice = selected(root)
    insist(choice==json.loads((root/"choice.json").read_text()),"selection disagrees with the screen")
    dest = root/"confirmation"
    dest.mkdir()
    for b in BLOCKS:
        with output(dest/name(b)) as f:
            host = metadata()
            insist((host["sources"],host["binary"])==(choice["source"],choice["binary"]),"engine changed")
            emit(f,host)
            spec = plan(choice,b)
            emit(f,spec)
            with PowerLog(f,power):
                for i,(role,arm,args) in enumerate(jobs(b,choice["index"])):
                    r = run(f,f"{b}-{role}-{arm}-{i}",args,timeout=spec["timeout"],dual_clock=True,
                            extra=dict(task=TASK,role=role,arm=arm,sequence=i))
                    insist(r["ok"],"failed job",r["label"])
            emit(f,metadata())


def stable(p):
    return {k:v for k,v in p.items() if k not in ("learner","train_s","evaluation_s")}


def block_data(file,b,choice,previous,totals,merged):
    from meter import measure
    stream = iter(read(file))
    host = next(stream)
    insist(host["event"]=="machine" and next(stream)==plan(choice,b),"plan")
    insist((host["sources"],host["binary"])==(choice["source"],choice["binary"]),"build")
    launches = {}
    initials = defaultdict(dict)
    rows = defaultdict(dict)
    for i,(role,arm,args) in enumerate(jobs(b,choice["index"])):
        r = next(stream)
        insist(r["role"]==role and r["launch_ns"]>previous and "uptime_launch_ns" in r and
               r["label"]==f"{b}-{role}-{arm}-{i}","order",b,i)
        previous = r["exit_ns"]
        g,models,policies = validate(r,TASK,i,(arm,args))
        c,s = g["config"][0],g["summary"][0]
        insist(c["hidden"]==choice[role]["width"] and c["layers"]==1 and c["interaction_init"]
               and c["fp16"] and c["encoder"]==2 and c["zero_value_head"] and
               c["epochs"]==2 and c["horizon"]==64 and not c["epoch_schedule"],"settings")
        insist(s["peak_footprint"]<8e9,"large footprint")
        for h,_ in models.values():
            for k in ("lr","entropy"):
                insist(abs(h[k]-choice[role][k])<1e-7,"wrong hyperparameter",k)
        key = role,arm
        insist(initials[key].keys().isdisjoint(models),"repeated seed")
        initials[key].update(models)
        rows[key].update(policies)
        if arm=="population":
            launches[role] = r,g
        totals["jobs"] += 1
        totals["episodes"] += len(policies)*GAMES
        totals["decisions"] += s["training_decisions"]
    sensor,end = next(stream),next(stream)
    insist(sensor["event"]=="power" and end["event"]=="machine" and next(stream,None) is None,"file length")
    for k in ("system","cpu","compiler","sources","binary"):
        insist(host[k]==end[k],"host change")
    for k,v in initials.items():
        insist(set(v)==set(block_seeds(b)) and v==initials[k[0],"population"],"initial weights",k)
    for seed in block_seeds(b):
        a,bias = [rows[role,"uniform"][seed,0]["eval_digest"] for role in ROLES]
        insist(a==bias,"uniform control")
    if choice["original"]["width"]==choice["selected"]["width"]:
        for seed in block_seeds(b):
            insist(len({initials[k,"population"][seed][1] for k in ROLES})==1,"same-width init")
    summary = {}
    for role,(r,g) in launches.items():
        if b==0:
            for key,value in rows[role,"population"].items():
                insist(stable(value)==stable(rows[role,"single"][key]),"standalone mismatch",role,key)
                totals["matched"] += 1
        final = [rows[role,"population"][s,POINTS[-1]] for s in block_seeds(b)]
        s = g["summary"][0]
        summary[role] = dict(summary=s,setup=g["ready"][0],exit_s=r["process_s"],
                             verified_s=(g["interval"][-1]["reported_ns"]-r["launch_ns"])*1e-9,
                             energy=measure(sensor["rows"],r),miss=sum(p["eval_success"]<GOAL for p in final),
                             zero=sum(p["eval_success"]==0 for p in final))
    for k,policies in rows.items():
        insist(merged[k].keys().isdisjoint(policies),"overlap")
        merged[k].update({idx:(p["eval_return"],p["eval_success"]) for idx,p in policies.items()
                          if idx[1]==0 or idx[1] in BUDGETS})
    return dict(block=b,arms=summary,sha256=sha256(file.read_bytes()).hexdigest()),previous


def stats(data,groups):
    import numpy as np
    from learner_stats import RESAMPLES,describe,paired
    all_keys = [s for j in BLOCKS for s in block_seeds(j)]
    singles = block_seeds(0)
    def values(setting,arm,seeds,t):
        return np.asarray([data[setting,arm][s,t] for s in seeds],dtype=np.float64)
    def results(a,b,role,t,keys):
        uniform,initial = [values(role,arm,keys,0)[:,0] for arm in ("uniform","initial")]
        ci = paired(np.column_stack([a,b,uniform,initial]),15_200_001+BUDGETS.index(t))
        limits = ci["return_ratio"]
        win = ci["success_difference"]
        absolute = min(a[:,1].mean(),b[:,1].mean())>=GOAL and min(a[:,0].mean(),b[:,0].mean())>uniform.mean()
        passes = bool(absolute and limits is not None and limits[0]>=.98 and win[0]>=-.02)
        return dict(t=t,n=len(keys),absolute=bool(absolute),passes=passes,ci=ci,
                    ratio=float(a[:,0].mean()/b[:,0].mean()) if b[:,0].mean()>0 else None,
                    difference=float((a[:,1]-b[:,1]).mean()))
    comparisons = []
    outcomes = {}
    for t in BUDGETS:
        old,new = [values(role,"population",all_keys,t) for role in ROLES]
        comparisons.append(dict(test="selected vs original",**results(new,old,"selected",t,all_keys)))
        for role,arm in zip(ROLES,(old,new),strict=True):
            solo = values(role,"single",singles,t)
            comparisons.append(dict(test=role+" vs solo",**results(arm[:N],solo,role,t,singles)))
            outcomes[role,t] = dict(setting=role,at=t,return_stats=describe(arm[:,0]),win_stats=describe(arm[:,1]),
                                    miss=int((arm[:,1]<GOAL).sum()),zero=int((arm[:,1]==0).sum()))
    def ci(x):
        return np.quantile(x,[.025,.975],axis=0).tolist()
    def failing(a):
        return np.column_stack([a[:,1]<GOAL,a[:,1]==0]).astype(float)
    delta = failing(new)-failing(old)
    rng = np.random.default_rng(15_200_003)
    distribution = []
    for first in range(0,RESAMPLES,128):
        m = min(128,RESAMPLES-first)
        distribution.append(delta[rng.integers(len(delta),size=(m,len(delta)))].mean(axis=1))
    bounds = ci(np.vstack(distribution))
    old_bad,new_bad = [failing(x)[:,0].astype(bool) for x in (old,new)]
    saved = int((old_bad&~new_bad).sum())
    lost = int((~old_bad&new_bad).sum())
    effect = [(1-g["arms"]["selected"]["summary"]["train_s"]/g["arms"]["original"]["summary"]["train_s"])
              for g in groups]
    rng = np.random.default_rng(15_200_004)
    durations = np.array(effect)[rng.integers(len(effect),size=(RESAMPLES,len(effect)))]
    passed = all(c["passes"] for c in comparisons) and bounds[1][0]<0
    return dict(outcomes=list(outcomes.values()),comparisons=comparisons,improved=passed,
                delta=delta.mean(axis=0).tolist(),limits=bounds,saved=saved,lost=lost,
                gain=median(effect),gain_ci=ci(np.median(durations,axis=1)))


def audit(root):
    selection = selected(root)
    insist(selection==json.loads((root/"choice.json").read_text()),"preselected setting")
    folder = root/"confirmation"
    insist(set(folder.iterdir())=={folder/name(b) for b in BLOCKS},"incomplete cohort")
    rows = defaultdict(dict)
    totals = defaultdict(int)
    groups = []
    previous = 0
    for b in BLOCKS:
        trial,previous = block_data(folder/name(b),b,selection,previous,totals,rows)
        groups.append(trial)
    insist(totals["matched"]==7168 and totals["decisions"]==11_264_000_000 and totals["jobs"]==1084
           and totals["episodes"]==(11_264*len(POINTS)+40*N)*GAMES,"counts",totals)
    return dict(selection=selection,totals=totals,groups=groups,**stats(rows,groups))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("lock","collect","audit"))
    cli.add_argument("root",type=Path)
    cli.add_argument("--power",action="store_true")
    cli.add_argument("--json",type=Path)
    args = cli.parse_args()
    if args.mode=="lock":
        selection = selected(args.root)
        with (args.root/"choice.json").open("x") as f:
            print(json.dumps(selection,sort_keys=True,indent=2),file=f)
        print(selection)
    if args.mode=="collect":
        collect(args.root,args.power)
    if args.mode=="audit":
        data = audit(args.root)
        if args.json:
            with args.json.open("x") as f:
                print(json.dumps(data,sort_keys=True,allow_nan=False),file=f)
        print("PASS accounting",dict(data["totals"]),"improvement test",data["improved"],data["limits"])

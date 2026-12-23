"""Balanced slow-workload comparisons. One process at a time, with immutable seed blocks."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import sys

from room import B, compare, select
import campaign
from campaign import TASKS, emit, metadata, output, read, run
from meter import PowerLog, measure
from quality import GAMES, GATES, N, FILE, MARKS, POINTS, flags
from validate import insist, validate

sys.path.insert(0,str(B/"epochs"))
from study import PIN

ARMS = ("fixed","scheduled")
CLOCKS = ("train","verified","exit")
SCHEDULES = {5:"249504=2",10:"249504=3,500000=2",15:"249504=3,500000=2"}
BLOCKS = range(10)


def tasks(choice):
    return sorted([*SCHEDULES]+([9] if choice!="ref" else []))


def group(t,j):
    s = 19_000_001+10_000*t+N*j
    return range(s,s+N)


def order(choice):
    for j in BLOCKS:
        current = tasks(choice)
        random.Random(19_020_001+j).shuffle(current)
        for t in current:
            yield t,j


def arms(t,j):
    flips = list(range(2))*5
    random.Random(19_030_001+t).shuffle(flips)
    return ARMS[::-1] if flips[j] else ARMS


def commands(t,j,choice):
    config = FILE.read_bytes()
    insist(hashlib.sha256(config).hexdigest()==PIN,"recipe")
    recipes = json.loads(config)
    ids = group(t,j)
    cmd = flags(recipes,t,ids.start,N)
    extra = [] if t==9 else ["--epoch-schedule",SCHEDULES[t]]
    yield "uniform","uniform",choice,cmd+["--mode","eval","--random-policy"]
    yield "initial","initial",choice,cmd+["--mode","eval"]
    for k in arms(t,j):
        build = "ref" if t==9 and k=="fixed" else choice
        yield k,"population",build,cmd+([] if k=="fixed" else extra)+MARKS
    if not j:
        keys = list(ids)
        random.Random(19_040_001+t).shuffle(keys)
        for seed in keys:
            yield "single","single",choice,flags(recipes,t,seed,1)+extra+MARKS


def relative(t,j):
    return f"{j:02d}-{TASKS[t]}.jsonl.gz"


def design(t,j,selection):
    choice = selection["choice"]
    trees = selection["plan"]["variants"]
    jobs = list(commands(t,j,choice))
    return dict(event="design",task=t,group=j,recipe=PIN,choice=choice,timeout=360,
                builds={name:trees[name]["metalpuffer"] for _,_,name,_ in jobs},
                calls=[[arm,build,args[args.index("--seed")+1]] for arm,_,build,args in jobs])


def preflight(choice):
    seen = set()
    count = Counter()
    first = Counter()
    for t,j in order(choice):
        ids = group(t,j)
        insist(seen.isdisjoint(ids),"overlap")
        seen.update(ids)
        programs = list(commands(t,j,choice))
        count.update(r for r,_,_,_ in programs)
        first[t,programs[2][0]] += 1
        insist(len(programs)==(516 if j==0 else 4),"commands")
        for role,_,_,cmd in programs:
            if t==9 or role in ("fixed","uniform","initial"):
                insist("--epoch-schedule" not in cmd,"fixed changes")
            else:
                insist(cmd[cmd.index("--epoch-schedule")+1]==SCHEDULES[t],"schedule changes")
    for t in tasks(choice):
        insist(first[t,"fixed"]==first[t,"scheduled"]==5,"order",t)
    insist(len(seen)==len(tasks(choice))*5120 and N==512 and GAMES==100,"policy count")
    print(len(seen),"policy pairs and",sum(count.values()),"calls",dict(count))
    return sum(count.values())


def collect(dest,power):
    directory = dest/"evidence"
    selection = select(directory)
    choice = selection["choice"]
    preflight(choice)
    folders = {k:dest/k for k in {"ref",choice}}
    def check_builds():
        for k,v in folders.items():
            insist(compare.stamp(v)==selection["plan"]["variants"][k],"tree changed",k)
    check_builds()
    pairs = directory/"pairs"
    pairs.mkdir()
    for t,j in order(choice):
        with output(pairs/relative(t,j)) as f:
            emit(f,metadata())
            plan = design(t,j,selection)
            emit(f,plan)
            with PowerLog(f,power):
                for no,(role,arm,build,cmd) in enumerate(commands(t,j,choice)):
                    orig = campaign.ROOT
                    campaign.ROOT = folders[build]
                    try:
                        x = run(f,f"{role}-{t}-{j}-{no}",cmd,timeout=plan["timeout"],dual_clock=True,
                                extra=dict(task=t,role=role,arm=arm,sequence=no,tree=build))
                    finally:
                        campaign.ROOT = orig
                    insist(x["ok"],"failed launch retained",x["label"])
                    insist(x["rows"][-1]["peak_footprint"]<8e9,"memory pressure")
            emit(f,metadata())
    check_builds()


def check_block(folder,t,j,selection,values):
    from analyze import stable
    from learner_stats import describe
    events = iter(read(folder/"pairs"/relative(t,j)))
    first = next(events)
    insist(first["event"]=="machine" and next(events)==design(t,j,selection),"plan")
    sources = {}
    inputs = defaultdict(dict)
    fields = defaultdict(dict)
    previous = start = 0
    for no,(name,arm,build,cmd) in enumerate(commands(t,j,selection["choice"])):
        r = next(events)
        insist(r["label"]==f"{name}-{t}-{j}-{no}" and r["tree"]==build and r["role"]==name,
               "order",t,j,no)
        insist(r["launch_ns"]>previous and "uptime_launch_ns" in r,"clock boundary")
        start = start or r["launch_ns"]
        previous = r["exit_ns"]
        g,models,rows = validate(r,t,no,(arm,cmd))
        summary = g["summary"][0]
        insist(summary["peak_footprint"]<8e9,"memory")
        insist(inputs[name].keys().isdisjoint(models),"reused seeds")
        inputs[name].update(models)
        fields[name].update(rows)
        if name in ARMS:
            exposure = {9:2_000_000,5:2_249_504,10:2_749_504,15:2_749_504}[t]
            samples = {5:3,9:2,10:4,15:4}[t]*1_000_000 if name=="fixed" else exposure
            insist(summary["gradient_samples"]==N*samples,"gradient samples")
            sources[name] = (r,g)
    sensor = next(events)
    last = next(events)
    insist(last["event"]=="machine" and sensor["event"]=="power" and next(events,None) is None,"end")
    insist(all(first[k]==last[k] for k in ("sources","binary","commit","compiler","system","cpu","ram")),
           "changed host")
    ids = group(t,j)
    insist(set(inputs["scheduled"])==set(ids) and len(inputs)==(5 if not j else 4),"cohort")
    for name,models in inputs.items():
        insist(models==inputs["scheduled"],"initialization mismatch",t,j,name)
    matches = singles = 0
    for key,record in fields["scheduled"].items():
        if t==9 or key[1]<=249_504:
            insist(stable(record)==stable(fields["fixed"][key]),"different reference",t,j,key)
            matches += 1
        if not j:
            insist(stable(record)==stable(fields["single"][key]),"different standalone",t,j,key)
            singles += 1
    insist(matches==N*(7 if t==9 else 4) and singles==(0 if j else 7*N),"checkpoint coverage")
    for role,rows in fields.items():
        out = values[role]
        insist(out.keys().isdisjoint(rows),"duplicate cohort")
        out.update({key:dict(eval_success=p["eval_success"],eval_return=p["eval_return"])
                    for key,p in rows.items() if key[1] in (0,100_000,1_000_000)})
    measures = {}
    for a,(r,g) in sources.items():
        summary = g["summary"][0]
        curve = []
        for i,at in enumerate(POINTS):
            fraction = [fields[a][s,at]["eval_success"] for s in ids]
            curve.append(dict(at=at,train=g["point"][i]["train_s"],
                              verified=(g["interval"][i]["reported_ns"]-r["launch_ns"])*1.e-9,
                              wins=describe(fraction),solved=sum(v>=GATES[t] for v in fraction)))
        measures[a] = dict(train=summary["train_s"],verified=curve[-1]["verified"],exit=r["process_s"],
                           summary=summary,energy=measure(sensor["rows"],r),curve=curve)
    return dict(task=t,block=j,first=start,last=previous,values=measures,comparisons=matches,
                singles=singles,launches=no+1,host=first["binary"])


def analyze_task(t,blocks,values):
    import numpy as np
    from analyze import comparison
    from learner_stats import describe
    insist([b["block"] for b in blocks]==list(BLOCKS),"blocks",t)
    keys = [seed for j in BLOCKS for seed in group(t,j)]
    tests = [comparison(values,ids,t,i,other,19_200_001) for i in (0,1)
             for other,ids in (("fixed",keys),("single",list(group(t,0))))]
    quality = all(check["passes"] for check in tests)
    times = {}
    scores = {}
    for a in ARMS:
        times[a] = {k:[b["values"][a][k] for b in blocks] for k in CLOCKS}
        policies = [values[a][s,1_000_000] for s in keys]
        rates = [p["eval_success"] for p in policies]
        scores[a] = dict(wins=describe(rates),returns=describe([p["eval_return"] for p in policies]),
                         missed=sum(v<GATES[t] for v in rates),zero=rates.count(0.))
    gains = np.asarray(times["fixed"]["train"])/np.asarray(times["scheduled"]["train"])-1
    rng = np.random.default_rng(19_300_001+t)
    draws = np.median(gains[rng.integers(10,size=(20_000,10))],axis=1)
    interval = np.quantile(draws,[.025,.975]).tolist()
    faster = int((gains>0).sum())
    change = float(median(gains))
    keep = bool(quality and interval[0]>0 and faster>=8 and change>.03) if t==9 else None
    passed = {key:quality and max(times["scheduled"][key])<30. for key in CLOCKS}
    return dict(checks=tests,scores=scores,clocks=times,gain=change,interval=interval,faster=faster,
                quality=quality,pass30=passed,keep=keep)


def audit(root):
    selection = select(root)
    choice = selection["choice"]
    n = preflight(choice)
    expected = {relative(t,j) for t,j in order(choice)}
    insist({p.name for p in (root/"pairs").iterdir()}==expected,"cohort files")
    values = {t:defaultdict(dict) for t in tasks(choice)}
    data = []
    for t,j in order(choice):
        result = check_block(root,t,j,selection,values[t])
        if data:
            insist(data[-1]["last"]<result["first"] and data[-1]["host"]==result["host"],"launch order")
        data.append(result)
    insist(sum(x["launches"] for x in data)==n,"launch count")
    results = {t:analyze_task(t,[b for b in data if b["task"]==t],scores) for t,scores in values.items()}
    return dict(screen=selection,blocks=data,results=results)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("collect","audit"))
    parser.add_argument("directory",type=Path)
    parser.add_argument("--power",action="store_true")
    parser.add_argument("--json",type=Path)
    parser.add_argument("--report",type=Path)
    args = parser.parse_args()
    if args.command=="collect":
        collect(args.directory.resolve(),args.power)
    else:
        from write import report
        data = audit(args.directory)
        if args.json:
            with args.json.open("x") as f:
                print(json.dumps(data,sort_keys=True,allow_nan=False),file=f)
        if args.report:
            with args.report.open("x") as f:
                f.write(report(data))
        for t,d in data["results"].items():
            print(TASKS[t],"30 s",d["pass30"],"change",d["gain"],"retain kernel",d["keep"])

"""Measure every on/off combination of the declared input and actor options."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from campaign import TASKS, emit, metadata, output, run
from quality import N, GAMES, GATES, POINTS, MARKS, FILE, flags
from meter import PowerLog
from validate import insist

PIN = "45494c966dee9248c5b85097907136be60d6afc01832303fe4b0b951421b0f95"
FACTORS = {3: ("interaction",),
           5: ("interaction","items"),
           10: ("history","bias"),
           14: ("interaction",),
           15: ("interaction","items","bias")}
OPTIONS = {"--interaction-init": ("interaction",0),
           "--interaction-gains": ("interaction",1),
           "--item-memory": ("items",0),
           "--history": ("history",0),
           "--action-bias": ("bias",1)}


def complete(task):
    return (1<<len(FACTORS[task]))-1


def enabled(task,mask):
    return [field for i,field in enumerate(FACTORS[task]) if (mask>>i)&1]


def key(task,mask):
    return f"{TASKS[task]}-{mask}"


def schedule():
    cells = [(t,m) for t in FACTORS for m in range(complete(t)+1)]
    random.Random(10100103).shuffle(cells)
    return cells


def group(task,pilot):
    start = 3_980_001+100*task if pilot else 10_100_001+10_000*task
    return range(start,start+(3 if pilot else N))


def commands(task,mask,pilot,neutral=False):
    raw = FILE.read_bytes()
    insist(sha256(raw).hexdigest()==PIN,"changed recipe")
    recipes = json.loads(raw)
    extra = recipes[TASKS[task]]
    seen = []
    for option,(name,args) in OPTIONS.items():
        if option not in extra:
            continue
        seen.append(name)
        if name not in enabled(task,mask):
            i = extra.index(option)
            del extra[i:i+1+args]
    insist(sorted(seen)==sorted(FACTORS[task]),"factor specification")
    if neutral:
        insist(task==15 and mask in (1,3) and "--action-bias" not in extra,"neutral bias control")
        extra.extend(["--action-bias","0,0,0,0,0,0,0"])
    seeds = group(task,pilot)
    common = flags(recipes,task,seeds.start,len(seeds))
    yield "uniform",common+["--mode","eval","--random-policy"]
    yield "initial",common+["--mode","eval"]
    pop = [("population",common+MARKS)]
    order = list(seeds[:100])
    random.Random(10_100_201+100*task+mask).shuffle(order)
    solo = [("single",flags(recipes,task,seed,1)+MARKS) for seed in order]
    yield from (solo+pop if schedule().index((task,mask))%2 else pop+solo)


def design(task,mask,pilot,neutral=False):
    plan = dict(event="design",task=task,mask=mask,pilot=pilot,recipe=PIN,timeout=360,
                factors=enabled(task,mask),gate=GATES[task],episodes=GAMES,points=list(POINTS),
                jobs=[[arm,cmd[cmd.index("--seed")+1]] for arm,cmd in commands(task,mask,pilot,neutral)])
    if neutral:
        plan["override_bias"] = [0]*7
    return plan


def collect(dest,pilot,power,neutral=False):
    dest.mkdir(parents=True)
    ok = True
    cells = [(15,1),(15,3)] if neutral else schedule()
    for t,m in cells:
        stem = key(t,m)
        with output(dest/(stem+".jsonl.gz")) as f:
            host = metadata()
            emit(f,host)
            plan = design(t,m,pilot,neutral)
            emit(f,plan)
            with PowerLog(f,power):
                for i,(arm,cmd) in enumerate(commands(t,m,pilot,neutral)):
                    r = run(f,f"{stem}-{i}",cmd,timeout=plan["timeout"],dual_clock=True,
                            extra=dict(task=t,mask=m,arm=arm,sequence=i))
                    ok &= r["ok"]
            after = metadata()
            emit(f,after)
            for name in ("binary","sources"):
                insist(host[name]==after[name],"engine changed",stem,name)
    insist(ok,"failed jobs retained in the archive")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--power",action="store_true")
    a = p.parse_args()
    collect(a.directory,a.pilot,a.power)

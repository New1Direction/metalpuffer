"""Freeze the population vs 512 independent single-process controls per task.

All policies are trained afresh. Use new output paths. Failed commands
are retained in order and never repeated or substituted.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

from campaign import TASKS, emit, metadata, output, run, settings
from meter import PowerLog
POINTS = (24_576, 49_152, 100_000, 249_504, 500_000, 749_856, 1_000_000)

HERE = Path(__file__).resolve().parent
FILE = HERE/"configs/confirm.json"
N = 512
GAMES = 100
GATES = (.95,.95,.95,.70,.60,.50,.85,.85,.70,.60,.80,.70,.70,.50,.70,.50)
ORDER = list(range(len(TASKS)))
random.Random(678912).shuffle(ORDER)
MARKS = ["--eval-at",",".join(map(str,POINTS))]


def seeds(i):
    first = 4_321_001+10_000*i
    return range(first,first+N)


def flags(recipes,i,seed,n):
    """Render the exact command once without redundant flag overrides."""
    base = settings(i,seed,n)
    extra = recipes[TASKS[i]]
    assert base[base.index("--eval-episodes")+1] == GAMES
    keys = [x for x in extra if isinstance(x,str) and x.startswith("--")]
    assert len(keys)==len(set(keys)), keys
    for key in keys:
        if key in base:
            pos = base.index(key)
            assert key in ("--layers","--hidden","--epochs","--horizon","--encoder","--arch")
            del base[pos:pos+2]
    return base+extra


def trials(recipes,i,stage):
    if stage=="estimate":
        yield "single",flags(recipes,i,3_500_101+i*1000,1)+MARKS
        return
    dev = stage=="smoke"
    order = list(seeds(i)) if not dev else [3_550_001+i*1000+j for j in range(3)]
    pop = flags(recipes,i,order[0],len(order))
    yield "uniform",pop+["--mode","eval","--random-policy"]
    yield "initial",pop+["--mode","eval"]
    random.Random(291217+i).shuffle(order)
    # Population first in precisely half the tasks, scalar first in half.
    before = ORDER.index(i)%2==0
    if before:
        yield "population",pop+MARKS
    for seed in order:
        yield "single",flags(recipes,i,seed,1)+MARKS
    if not before:
        yield "population",pop+MARKS


def collect(f,recipes,conf,i,stage,power):
    info = metadata()
    emit(f,info)
    order = list(trials(recipes,i,stage))
    emit(f,dict(event="design",stage=stage,task=i,env=TASKS[i],points=POINTS,
                gate=GATES[i],episodes=GAMES,config_sha=hashlib.sha256(conf).hexdigest(),
                recipes=recipes,order=[(label,args[args.index("--seed")+1]) for label,args in order]))
    ok = True
    with PowerLog(f,power):
        for k,(arm,args) in enumerate(order):
            rec = run(f,f"{arm}-{TASKS[i]}-{k}",args,timeout=360,dual_clock=True,
                      extra=dict(task=i,arm=arm,sequence=k))
            ok &= rec["ok"]
    after = metadata()
    emit(f,after)
    for key in ("sources","binary"):
        if info[key]!=after[key]:
            raise RuntimeError(f"{key} changed during experiment")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["estimate","smoke","confirm"])
    p.add_argument("out",type=Path)
    p.add_argument("--config",type=Path,default=FILE)
    p.add_argument("--power",action="store_true")
    p.add_argument("--tasks",type=int,nargs="+",choices=range(len(TASKS)),default=ORDER)
    opts = p.parse_args()
    if opts.stage=="confirm" and opts.config.resolve()!=FILE.resolve():
        p.error("The confirmatory recipes are frozen")
    conf = opts.config.read_bytes()
    recipes = json.loads(conf)
    assert tuple(recipes)==TASKS
    assert len(opts.tasks)==len(set(opts.tasks))
    opts.out.mkdir(parents=True,exist_ok=False)
    ok = True
    for i in opts.tasks:
        with output(opts.out/(TASKS[i]+".jsonl.gz")) as f:
            ok &= collect(f,recipes,conf,i,opts.stage,opts.power)
    if not ok:
        sys.exit("Failures retained. Inspect the run records.")


if __name__=="__main__":
    main()

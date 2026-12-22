"""Run the fixed-vs-scheduled supplemental experiment in its registered order."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

HOME = Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parent))
from campaign import TASKS, emit, metadata, output, run
from meter import PowerLog
from quality import GAMES, GATES, FILE, MARKS, POINTS, flags
from validate import insist

ORDER = (10,5,15)
EXTRA = ["--epoch-schedule","100000=2"]
PIN = "45494c966dee9248c5b85097907136be60d6afc01832303fe4b0b951421b0f95"


def seeds(task,pilot,repeat=None):
    if repeat is not None:
        insist(not pilot and 0<=repeat<10,"unknown repetition")
        start = 14_000_001+10_000*task+512*repeat
        return range(start,start+512)
    start = 3_833_001+1024*task if pilot else 9_100_001+10_000*task
    return range(start,start+(32 if pilot else 512))


def jobs(task,pilot,repeat=None):
    source = FILE.read_bytes()
    insist(sha256(source).hexdigest()==PIN,"wrong recipe")
    cfg = json.loads(source)
    group = seeds(task,pilot,repeat)
    extra = ["--epoch-schedule","100000=3"] if repeat is not None and task==15 else EXTRA
    full = flags(cfg,task,group.start,len(group))
    yield "uniform","uniform",full+["--mode","eval","--random-policy"]
    yield "initial","initial",full+["--mode","eval"]
    individuals = []
    if not pilot and repeat in (None,0):
        order = list(group)
        random.Random((910107 if repeat is None else 14_002_101)+task).shuffle(order)
        for seed in order:
            individuals.append(("single","single",flags(cfg,task,seed,1)+extra+MARKS))
    reverse = (ORDER.index(task)+(repeat or 0))%2==1
    pair = [("fixed","population",full+MARKS),("scheduled","population",full+extra+MARKS)]
    if reverse:
        yield from individuals
        yield from reversed(pair)
    else:
        yield from pair
        yield from individuals


def design(task,pilot,repeat=None):
    spec = dict(event="design",task=task,pilot=pilot,recipe=PIN,points=list(POINTS),
                timeout=360,gate=GATES[task],episodes=GAMES,
                jobs=[[role,cmd[cmd.index("--seed")+1]] for role,_,cmd in jobs(task,pilot,repeat)])
    if repeat is not None:
        spec.update(repeat=repeat,late=3 if task==15 else 2)
    return spec


def collect(root,pilot,power,repeat=None):
    root.mkdir(parents=True)
    success = True
    for task in ORDER:
        with output(root/(TASKS[task]+".jsonl.gz")) as f:
            start = metadata()
            emit(f,start)
            plan = design(task,pilot,repeat)
            emit(f,plan)
            with PowerLog(f,power):
                for no,(role,arm,cmd) in enumerate(jobs(task,pilot,repeat)):
                    rec = run(f,f"{role}-{TASKS[task]}-{no}",cmd,timeout=plan["timeout"],
                              extra=dict(task=task,role=role,arm=arm,sequence=no),dual_clock=True)
                    success &= rec["ok"]
            end = metadata()
            emit(f,end)
            insist(start["binary"]==end["binary"] and start["sources"]==end["sources"],"build changed")
    insist(success,"one or more commands failed")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--power",action="store_true")
    opt = p.parse_args()
    collect(opt.root,opt.pilot,opt.power)

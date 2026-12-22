#!/usr/bin/env python3
"""Wall-time scaling, matched kernel controls, sustained runs and profiles."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from campaign import TASKS, emit, output, metadata, run
from quality import FILE, MARKS, flags
from meter import PowerLog

COUNTS = tuple(1 << i for i in range(11))

STUDIES = ("scale","sustained","paths","profile","capacity","endurance")
PASSES = 3
STEPS = 1_000_000
RECIPES = json.loads(FILE.read_text())


def replace(args,key,value):
    args[args.index(key)+1] = value


def recipe(task,seed,n,variant="release",mode="train"):
    """Keep the registered schedule. Only train launches evaluate policies."""
    args = flags(RECIPES,task,seed,n)
    if variant in ("large","large-direct"):
        replace(args,"--hidden",64)
        replace(args,"--layers",2)
    if variant in ("direct","large-direct"):
        args.append("--no-pose-cache")
    if variant=="features":
        args.append("--no-projection")
    if variant=="float":
        args[args.index("--fp16")] = "--fp32"
    if variant=="single-pass":
        replace(args,"--epochs",1)
    if mode=="train":
        args += MARKS
    elif mode=="profile":
        replace(args,"--steps-per-learner",8192)
        replace(args,"--eval-episodes",0)
        args += ["--profile"]
    else:
        replace(args,"--eval-episodes",0)
        args += ["--mode",mode]
    return args


def repeat_count(study,task):
    if study in ("endurance","sustained"):
        return 50 if task==1 else 20
    return {"scale":PASSES,"capacity":PASSES,"paths":PASSES,"profile":1}[study]


def variants(task):
    return ("release","direct","features","large","large-direct","float","single-pass") if task==1 else ("release",)


def counts(study):
    if study=="capacity":
        return [*COUNTS,2048]
    return list(COUNTS) if study=="scale" else [512]


def schedule(study,task):
    if study=="paths" and task!=1:
        raise ValueError("The pose control requires Empty-8x8")
    sizes = counts(study)
    modes = ["train","env","inference"] if study in ("scale","capacity") else [
        "profile" if study=="profile" else "train"]
    options = list(variants(task)) if study in ("paths","profile") else ["release"]
    base = {"capacity":7_100_001+task*10_000,"scale":3_001_001+task*5000,"sustained":2_400_001+task*30000,
            "endurance":11_000_001+task*30_000,"paths":3_111_001,"profile":3_131_001+task*2000}[study]
    for rep in range(repeat_count(study,task)):
        seed = base+rep*max(sizes)
        order = [(count,mode,variant) for count in sizes for mode in modes for variant in options]
        random.Random(123551+rep+100*task).shuffle(order)
        for count,mode,variant in order:
            label = f"{study}-{TASKS[task]}-{mode}-{variant}-{count}-{rep}"
            spec = dict(study=study,task=task,count=count,mode=mode,variant=variant,rep=rep)
            yield label,spec,recipe(task,seed,count,variant,mode)


def design(study,task):
    plan = dict(event="design",study=study,task=task,counts=counts(study),
                repeats=repeat_count(study,task),config_sha=hashlib.sha256(FILE.read_bytes()).hexdigest())
    if study!="profile":
        plan["dual_clock"] = True
    return plan


def execute(study,task,dest,power):
    ok = True
    with output(dest) as out:
        emit(out,metadata())
        emit(out,design(study,task))
        with PowerLog(out,power):
            for label,spec,args in schedule(study,task):
                result = run(out,label,args,extra=dict(spec=spec),dual_clock=study!="profile")
                ok &= result["ok"]
                if study in ("capacity","endurance") and (not ok or result["rows"][-1]["peak_footprint"]>=8_000_000_000):
                    raise RuntimeError(f"Stopped at {label} after a failed run or footprint >=8 GB")
        emit(out,metadata())
    return ok


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",choices=STUDIES)
    p.add_argument("dest",type=Path)
    p.add_argument("--tasks",type=int,nargs="+",choices=range(len(TASKS)),default=[1])
    p.add_argument("--power",action="store_true")
    args = p.parse_args()
    args.dest.mkdir(parents=True)
    if len(set(args.tasks))!=len(args.tasks):
        p.error("Duplicate task")
    ok = True
    for task in args.tasks:
        ok &= execute(args.study,task,args.dest/(TASKS[task]+".jsonl.gz"),args.power)
    if not ok:
        raise SystemExit("Failed runs retained")

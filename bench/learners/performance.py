#!/usr/bin/env python3
"""Synchronized M4 development profiling and scaling, with failed runs retained."""
import argparse
import random

from campaign import emit, metadata, output, run, settings
from meter import PowerLog

COUNTS = tuple(1 << i for i in range(11))


def cases(args):
    if args.study == "initial":
        for n in (1,64,512):
            for mode in ("env","inference","train","profile"):
                flags = settings(1,390_000,n,65_536)+["--eval-episodes",0]
                flags += ["--profile"] if mode == "profile" else ["--mode",mode]
                yield f"{mode}-{n}", flags
        for n in (64,128,256,512,1024):
            yield f"budget-{n}", settings(1,530_000,n)+["--eval-at","100000,1000000"]
    elif args.study == "scaling":
        for rep in range(args.repeats):
            ordered = list(COUNTS)
            random.Random(715+rep).shuffle(ordered)
            for n in ordered:
                for mode in ("train","inference","env"):
                    flags = settings(args.task,580_000+rep*10_000,n,args.steps)
                    flags += ["--mode",mode]+args.flags
                    yield f"{mode}-{n}-{rep}", flags
    elif args.study == "thermal":
        for rep in range(args.repeats):
            yield f"thermal-{rep}",settings(args.task,720_000+rep*10_000,512,args.steps)+args.flags
    else:
        for n in args.learners:
            flags = settings(args.task,880_000,n,args.steps)
            yield f"profile-{n}", flags+args.flags+["--eval-episodes",0,"--profile"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("study",choices=["initial","scaling","thermal","profile"])
    p.add_argument("out")
    p.add_argument("--power",action="store_true")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--steps",type=int,default=100_000)
    p.add_argument("--task",type=int,default=1)
    p.add_argument("--learners",type=int,nargs="+",default=[512])
    p.add_argument("--flags",nargs=argparse.REMAINDER,default=[])
    args = p.parse_args()
    ok = True
    with output(args.out) as f:
        emit(f,metadata())
        with PowerLog(f,args.power):
            for label, flags in cases(args):
                ok &= run(f,label,flags)["ok"]
        emit(f,metadata())
    if not ok:
        raise SystemExit("failures recorded")


if __name__ == "__main__":
    main()

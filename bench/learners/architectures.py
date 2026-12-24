#!/usr/bin/env python3
"""Development only. Compare model cost alongside final and intermediate quality."""
import argparse
import random

from campaign import TASKS, emit, metadata, output, run, settings

# Width, number of layers, epochs, time steps, and starting learning rate.
RECIPES = [
    (64,2,2,64,.003),
    (64,2,1,64,.003),
    (64,1,1,64,.003),
    (32,2,1,64,.003),
    (32,1,1,64,.003),
    (16,1,1,64,.003),
    (32,1,2,64,.003),
    (32,1,1,32,.006),
    (32,1,1,128,.006),
    (32,2,2,64,.0015),
    (64,2,2,64,.0015),
    (16,1,1,32,.006),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--learners",type=int,default=64)
    p.add_argument("--tasks",type=int,nargs="+",default=[1,3])
    p.add_argument("--ids",type=int,nargs="+",default=list(range(len(RECIPES))))
    args = p.parse_args()
    cases = [(task,index) for index in args.ids for task in args.tasks]
    random.Random(718).shuffle(cases)
    ok = True
    with output(args.out) as f:
        emit(f,metadata())
        for task, index in cases:
            w,l,e,t,rate = RECIPES[index]
            flags = settings(task,975000+task*1000,args.learners)
            flags += ["--hidden",w,"--layers",l,"--epochs",e,"--horizon",t,
                      "--lr",rate,"--eval-at","100000,1000000"]
            ok &= run(f,f"{TASKS[task]}-{index}",flags,extra=dict(recipe=index,task=task))["ok"]
        emit(f,metadata())
    if not ok:
        raise SystemExit("Failures recorded")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Exploratory quality screen on disjoint development seeds only.

One file per screen. Within one shape all candidates train in the same
Metal population. The same seed is never assigned to two live models.
"""
import argparse
from pathlib import Path
import tempfile

from campaign import emit, metadata, output, run, settings, TASKS

# lr, entropy, discount, lambda, advantage normalization, value loss weight
SCREEN = [
    (.003, .01, .99, .95, 1, .5),
    (.005, .01, .99, .95, 1, .5),
    (.01, .01, .99, .95, 1, .5),
    (.003, .04, .99, .95, 1, .5),
    (.005, .04, .99, .95, 1, .5),
    (.01, .04, .99, .95, 1, .5),
    (.003, .01, .998, .99, 1, .5),
    (.006, .01, .998, .99, 1, .5),
    (.003, .04, .998, .99, 1, .5),
    (.006, .04, .998, .99, 1, .5),
    (.003, .01, 1., 1., 1, .5),
    (.006, .01, 1., 1., 1, .5),
    (.003, .001, .998, .99, 0, .5),
    (.006, .001, .998, .99, 0, .5),
    (.003, .06, .99, .95, 1, .05),
    (.006, .06, .99, .95, 1, .05),
]


SPARSE = [(lr,ent,1.,1.,norm,vf)
          for lr in (.0015,.004,.01,.02)
          for ent,norm,vf in ((0,0,0),(0,0,.5),(0,1,.5),(.001,1,.5))]


FOCUS = [(lr,0.,1.,1.,0,.5,decay,beta)
         for lr in (.0015,.0025,.0035,.0045,.0055)
         for decay,beta in ((1,.9),(0,.9),(1,.5),(0,.5))]


REPLAY = [(lr,0.,1.,1.,0,.5,decay,beta)
          for lr in (.0005,.001,.0015,.002,.0025)
          for decay,beta in ((1,.9),(0,.9),(1,.5),(0,.5))]


RECALL = [(lr,ent,gamma,gae,norm,.5,1,.9)
          for lr in (.0015,.003,.006,.01)
          for ent,gamma,gae,norm in ((.01,.99,.95,1),(.04,.99,.95,1),(.04,.998,.99,1),
                                     (.1,1.,1.,1),(.001,.998,.99,0),(.01,1.,1.,0))]


RAPID = [(lr,ent,gamma,gae,1,vf,1,.9)
         for lr in (.003,.005,.008,.012)
         for ent,gamma,gae,vf in ((.01,.99,.95,.5),(.04,.99,.95,.5),
                                   (.02,.998,.99,.5),(.06,.99,.95,.05),(.1,.98,.95,.05))]


TRACE = [(lr,0.,gamma,gae,norm,.5,1,.5)
         for lr in (.00075,.0015,.0025,.004)
         for gamma,gae,norm in ((.99,.9,0),(.99,.95,0),(1.,.98,0),(1.,.995,0),
                                (.99,.95,1),(1.,.98,1),(1.,1.,1),(1.,1.,0))]


# Lower variance accumulation time, strengthen the Adam denominator
# for tiny gradients and vary backbone learning rate without adding
# intrinsic rewards to sparse games.
MOMENTS = [(lr,0.,1.,.98,0,.5,1,b1,b2,eps)
           for lr in (.0015,.003,.006,.012)
           for b1,b2 in ((.5,.999),(.9,.95),(0.,.95),(.5,.98))
           for eps in (1e-5,1e-4,1e-3)]


MOVEMENT = [(lr,ent,.99,.95,1,vf,1,b1)
            for lr in (.006,.01,.014,.018,.024)
            for ent,vf,b1 in ((.025,.5,.9),(.04,.5,.9),(.06,.5,.9),(.04,.1,.9),
                              (.04,.5,.6),(.04,.1,.6))]


TRANSPORT = [(lr,0.,gamma,gae,0,.5,1,b1)
             for lr in (.00075,.00125,.00175,.0025,.0035)
             for gamma,gae in ((.99,.93),(.99,.95),(.995,.96),(.995,.97))
             for b1 in (.1,.65)]


def trial(seed, row):
    lr,ent,gamma,gae,norm,vf = row[:6]
    decay,beta = row[6:8] or (1,.9)
    beta2,eps = row[8:] or (.999,1e-5)
    return f"{seed},adamw,{decay},{norm},{lr},{ent},.2,{gamma},{gae},{vf},.5,0,{beta},{beta2},{eps},.95"


def screen(f, args, task):
    grids = dict(transport=TRANSPORT,movement=MOVEMENT,moments=MOMENTS,trace=TRACE,rapid=RAPID,
                 recall=RECALL,replay=REPLAY,focus=FOCUS,sparse=SPARSE)
    grid = next((variants for flag,variants in grids.items() if getattr(args,flag)),SCREEN)
    n = len(grid)*args.reps
    seed = args.seed+task*1000
    if seed+n >= 4_000_000:
        raise ValueError("development seeds must be below four million")
    rows = [trial(seed+j,grid[j%len(grid)]) for j in range(n)]
    flags = settings(task,seed,n)
    flags += ["--layers",args.layers,"--hidden",args.width,"--epochs",args.epochs,
              "--eval-at","100000,500000,1000000","--eval-episodes",args.episodes]
    if args.early:
        flags[flags.index("--eval-at")+1] = "24576,49152,100000"
        flags.extend(["--stop-at",100000])
    flags.extend(args.flags)
    with tempfile.TemporaryDirectory() as tmp:
        hp = Path(tmp)/"cohort.csv"
        hp.write_text("\n".join(rows))
        flags += ["--hyper-file",hp]
        if args.untrained:
            at = flags.index("--eval-at")
            del flags[at:at+2]
            flags.extend(["--mode","eval"])
        return run(f,TASKS[task],flags,extra=dict(grid=grid,task=task,replicates=args.reps))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--tasks",type=int,nargs="+",default=list(range(16)))
    p.add_argument("--width",type=int,default=32)
    p.add_argument("--layers",type=int,default=1)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--reps",type=int,default=16)
    p.add_argument("--episodes",type=int,default=32)
    p.add_argument("--seed",type=int,default=1_100_000)
    p.add_argument("--untrained",action="store_true")
    p.add_argument("--sparse",action="store_true")
    p.add_argument("--focus",action="store_true")
    p.add_argument("--replay",action="store_true")
    p.add_argument("--recall",action="store_true")
    p.add_argument("--rapid",action="store_true")
    p.add_argument("--transport",action="store_true")
    p.add_argument("--movement",action="store_true")
    p.add_argument("--moments",action="store_true")
    p.add_argument("--trace",action="store_true")
    p.add_argument("--early",action="store_true")
    p.add_argument("--flags",nargs=argparse.REMAINDER,default=[])
    args = p.parse_args()
    ok = True
    with output(args.out) as f:
        emit(f,metadata())
        for task in args.tasks:
            ok &= screen(f,args,task)["ok"]
        emit(f,metadata())
    if not ok:
        raise SystemExit("Failures recorded")

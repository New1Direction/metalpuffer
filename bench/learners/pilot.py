"""Full-budget development pilot. No confirmatory seeds."""
import argparse
import json
from pathlib import Path

from campaign import TASKS, emit, metadata, output, run, settings

HERE = Path(__file__).resolve().parent
POINTS = (24_576, 49_152, 100_000, 249_504, 500_000, 749_856, 1_000_000)


def candidates(recipes,task,n,start,episodes=32,points=POINTS):
    seed = start+task*1_000
    assert n <= 1000 and 0 < seed and seed+n <= 4_000_000
    config = settings(task,seed,n)+recipes[TASKS[task]]+["--eval-episodes",episodes]
    marks = ["--eval-at",",".join(map(str,points))]
    if {"--interaction-init","--interaction-gains","--action-bias"}.intersection(config):
        yield "prior",config+["--mode","eval"]
    yield "train",config+marks


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--config",type=Path,default=HERE/"configs/pilot.json")
    p.add_argument("--learners",type=int,default=128)
    p.add_argument("--episodes",type=int,default=32)
    p.add_argument("--tasks",type=int,nargs="+",default=range(16))
    p.add_argument("--seed",type=int,default=1_225_000)
    args = p.parse_args()
    recipes = json.loads(args.config.read_text())
    ok = True
    with output(args.out) as f:
        emit(f,metadata())
        for i in args.tasks:
            for kind,flags in candidates(recipes,i,args.learners,args.seed,args.episodes):
                ok &= run(f,kind+"-"+TASKS[i],flags,extra=dict(task=i,arm=kind))["ok"]
        emit(f,metadata())
    if not ok:
        raise SystemExit("Failures recorded")

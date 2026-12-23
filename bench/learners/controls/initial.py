"""Score the common starting points, including trained-from-scratch priors."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"navix_compare"))
from bridge import NAMES, Engine, EPISODES, digest
from launch import jobs
from validate import insist


def ids(task):
    pairs = [j for j in jobs("objects") if j["task"]==task]
    expected = list(range(6_300_001+task*10_000,6_300_033+task*10_000))
    for engine in ("matched","metal"):
        for budget in (100_000,1_000_000):
            seeds = sorted(s for j in pairs if (j["engine"],j["budget"])==(engine,budget)
                           for s in range(j["seed"],j["seed"]+j["learners"]))
            insist(seeds==expected,"initialization keys",engine,budget)
    return np.array(expected,dtype=np.uint32)


def evaluate(task):
    engine = Engine(task,True)
    seeds = ids(task)
    weights = engine.weights(seeds)
    insist(len(set(map(digest,weights)))==len(seeds),"repeated initialization")
    games = engine.games(seeds,weights)
    r = games["reward"]
    insist(r.shape==(32,EPISODES) and EPISODES==100,"episodes")
    print(NAMES[task],digest(weights),float(r.mean(dtype=np.float64)),float((r>0).mean()),flush=True)
    return dict(seeds=seeds,weights=weights,**games)


def run(folder,check):
    if not check:
        folder.mkdir(parents=True)
    for task in NAMES:
        file = folder/f"{task}.npz"
        raw = evaluate(task)
        if check:
            with np.load(file,allow_pickle=False) as f:
                insist(set(f.files)==set(raw),"initialization fields")
                for k,v in raw.items():
                    insist(f[k].shape==v.shape and f[k].dtype==v.dtype and
                           digest(f[k])==digest(v),"initialization",task,k)
        else:
            with file.open("xb") as fp:
                np.savez_compressed(fp,**raw)
    print("PASS",32*len(NAMES),"initial models,",32*len(NAMES)*EPISODES,"held-out games")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    run(args.folder,args.check)

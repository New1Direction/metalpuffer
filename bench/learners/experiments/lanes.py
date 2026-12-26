"""Check complete FP32 trajectories against the original sample-major buffers."""
import argparse
from pathlib import Path

from equivalence import (DUMP, ROOT, TASKS, emit, execute, insist, metadata, output,
                         read, signature, stamp)

BUFFERS = DUMP+("x","heads","delta","records","items")


def cases():
    # Task, number of worlds, horizon, minibatches, extra flags
    tests = [(1,7,8,4,"--optimizer muon"),
             (3,17,4,1,"--refresh-gae --interaction-init"),
             (4,16,8,1,"--refresh-gae --tiles 16x16x16"),
             (5,16,8,1,"--refresh-gae --interaction-init"),
             (8,13,8,2,"--tiles 8x16x16 --weight-decay .1"),
             (6,3,8,2,"--rollout-groups 3")]
    for task,lanes,length,batches,extra in tests:
        seed = 3_970_001+task*512
        batch = lanes*length
        flags = ["--env","minigrid-"+TASKS[task],"--learners",512,"--seed",seed,
                 "--envs-per-learner",lanes,"--steps-per-learner",5*batch-1,
                 "--fp32","--encoder","objects","--item-memory","--hidden",32,
                 "--layers",1,"--epochs",2,"--horizon",length,"--minibatches",batches,
                 "--eval-episodes",7,"--eval-at",batch+3,*extra.split()]
        yield TASKS[task],flags,list(range(seed,seed+512))


def collect(file,reference):
    with output(file) as f:
        emit(f,dict(event="start",baseline=stamp(reference),candidate=stamp(ROOT),host=metadata()))
        for name,flags,seeds in cases():
            a = execute(name+"/baseline",flags,reference,buffers=BUFFERS)
            b = execute(name+"/candidate",flags,ROOT,buffers=BUFFERS)
            emit(f,dict(name=name,baseline=a,candidate=b,flags=flags))
        emit(f,dict(event="end",baseline=stamp(reference),candidate=stamp(ROOT),host=metadata()))


def check(file):
    it = iter(read(file))
    start = next(it)
    count = files = 0
    for name,flags,seeds in cases():
        rec = next(it)
        insist(rec["name"]==name and rec["flags"]==flags,"different spec",name)
        a,b = rec["baseline"],rec["candidate"]
        for x in (a,b):
            insist(x["ok"] and x["rc"]==0,"failed",name,x.get("error"),x.get("trace"))
            insist(x["config"]["inputs"]==176 and not x["config"]["fp16"],"inputs",name)
            insist(list(x["checkpoints"])==[f"seed-{s}.ckpt" for s in seeds],"models",name)
            insist(sorted(x["extra"])==sorted(BUFFERS),"dump",name)
            insist([p["seed"] for p in x["policies"]]==seeds*2,"metrics",name)
        insist(a["config"].get("observation_lanes",1)==1 and b["config"]["observation_lanes"]==16,
               "layouts",name)
        insist(signature(a["policies"])==signature(b["policies"]),"changed training",name)
        for key in ("checkpoints","init"):
            insist(a[key]==b[key],"changed",key,name)
        for key in BUFFERS:
            insist(a["extra"][key]==b["extra"][key],"changed",key,name)
        count += len(seeds)
        files += len(BUFFERS)
    end = next(it)
    insist(start["event"]=="start" and end["event"]=="end" and next(it,None) is None,"extra records")
    for key in ("baseline","candidate"):
        insist(start[key]==end[key],"changed source",key)
    print(f"PASS {count:,} complete FP32 policies and {files} sample-major buffer comparisons")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    p.add_argument("--reference",type=Path)
    args = p.parse_args()
    if args.reference:
        collect(args.file,args.reference)
    check(args.file)

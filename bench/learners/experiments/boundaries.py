"""Ensure changing Metal kernel schedules never changes a model or gradient."""
import argparse
from pathlib import Path

from equivalence import (DUMP, ROOT, TASKS, emit, execute, insist, metadata, output,
                         read, signature, stamp)


def cases():
    # task, learners, lanes, time rows, minibatches, width, extra flags
    shapes = [
        (0,1,9,32,4,16,"--fp16 --weight-decay .2"),
        (0,16,9,32,4,16,"--fp16 --weight-decay .2"),
        (0,63,15,24,4,16,"--fp16 --optimizer muon"),
        (0,127,17,16,2,16,"--fp16"),
        (0,128,17,16,4,16,"--fp16 --weight-decay .01"),
        (1,128,17,32,2,16,"--fp16 --optimizer muon"),
        (1,512,16,64,1,16,"--fp16 --weight-decay .15"),
        (2,139,32,32,1,16,"--fp16"),
        (3,31,19,16,1,32,"--fp16 --encoder objects --refresh-gae"),
        (4,32,3,24,3,32,"--fp32 --optimizer muon"),
        (5,64,17,24,3,32,"--fp16 --encoder objects --item-memory"),
        (5,512,16,16,1,32,"--fp16 --encoder objects --item-memory --refresh-gae"),
        (6,65,17,32,4,48,"--fp16 --weight-decay .01"),
        (8,15,8,32,1,32,"--fp16"),
        (8,255,16,8,2,32,"--fp16"),
        (8,256,27,8,2,32,"--fp16"),
        (8,512,16,16,1,32,"--fp16 --refresh-gae"),
        (8,260,17,16,2,32,"--fp32 --encoder objects --history --optimizer muon"),
        (9,5,13,32,4,32,"--fp16 --rollout-groups 3"),
        (10,32,7,32,4,16,"--fp16 --arch mingru --history --obs first-person"),
        (10,128,17,16,2,16,"--fp16 --arch mingru --history --obs first-person --optimizer muon"),
        (10,512,16,16,2,16,"--fp16 --arch mingru --history --obs first-person"),
        (10,128,17,24,4,32,"--fp16 --arch mingru --history --obs first-person"),
        (15,257,16,16,2,32,"--fp16 --encoder objects --item-memory"),
    ]
    for i,(task,n,e,t,b,h,opt) in enumerate(shapes):
        seed = 3_920_001+512*i
        args = ["--env","minigrid-"+TASKS[task],"--learners",n,"--seed",seed,
                "--envs-per-learner",e,"--steps-per-learner",4*e*t-1,"--horizon",t,
                "--epochs",3,"--minibatches",b,"--hidden",h,"--layers",1,
                "--eval-episodes",5,"--eval-at",e*t+3,*opt.split()]
        yield f"{i}-{TASKS[task]}",args,range(seed,seed+n)


def collect(file,reference):
    with output(file) as f:
        emit(f,dict(event="plan",reference=stamp(reference),candidate=stamp(ROOT),host=metadata()))
        for name,args,_ in cases():
            before = execute(name+"/before",args,reference)
            tensors = execute(name+"/tensors",args,ROOT)
            after = execute(name+"/after",args,ROOT,dump=False)
            emit(f,dict(name=name,flags=args,before=before,tensors=tensors,after=after))
        emit(f,dict(event="end",reference=stamp(reference),candidate=stamp(ROOT),host=metadata()))


def audit(file):
    it = iter(read(file))
    first = next(it)
    total = count = 0
    for name,args,seeds in cases():
        r = next(it)
        insist(r["name"]==name and r["flags"]==args,"case",name)
        a,b,c = r["before"],r["tensors"],r["after"]
        for arm in (a,b,c):
            insist(arm["ok"] and arm["rc"]==0,"failed run",name,arm.get("error"),arm.get("trace",""))
            insist(list(arm["checkpoints"])==[f"seed-{s}.ckpt" for s in seeds],"keys",name)
            insist([p["seed"] for p in arm["policies"]]==list(seeds)*2,"policies",name)
            insist(arm["config"]["learners"]==len(seeds),"cohort",name)
        insist(signature(a["policies"])==signature(b["policies"])==signature(c["policies"]),"metrics",name)
        for k in ("checkpoints","init"):
            insist(a[k]==b[k]==c[k],"mismatch",name,k)
        insist(sorted(a["extra"])==sorted(DUMP) and a["extra"]==b["extra"] and not c["extra"],
               "diagnostic buffers",name)
        insist(b["config"]==c["config"],"shape changed in diagnostic mode",name)
        count += 1
        total += len(seeds)
    last = next(it)
    insist(first["event"]=="plan" and last["event"]=="end" and next(it,None) is None,"inputs")
    for key in ("reference","candidate"):
        insist(first[key]==last[key],"source changed",key)
    print(f"PASS {count} dispatch cases, {total} complete checkpoint triples, {total*2} policy record triples, "
          f"{count*len(DUMP)} diagnostic buffer pairs")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--reference",type=Path,help="Collect against this built tree")
    opt = p.parse_args()
    if opt.reference:
        collect(opt.archive,opt.reference.resolve())
    audit(opt.archive)

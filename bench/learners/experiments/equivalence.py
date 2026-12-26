"""Compare complete checkpoints and gradient buffers against a frozen build."""
import argparse
import hashlib
import io
from pathlib import Path
import tempfile
import traceback

from compare import campaign, ROOT, signature, stamp
from campaign import TASKS, emit, read, output, metadata
from release import recipe, replace
from validate import io_check, insist

SEED = 3_900_001
COUNT = 5
DUMP = ("grad","actors","scores")


def matrix():
    for i in range(16):
        args = recipe(i,SEED+100*i,COUNT)
        pos = args.index("--eval-at")
        del args[pos:pos+2]
        replace(args,"--steps-per-learner",4157)
        replace(args,"--eval-episodes",17)
        yield "registered-"+TASKS[i],[*args,"--eval-at",2113]
    # Exercise non-power-of-two tails and bounds on either side of one
    # SIMD group, the smaller final minibatch, multimatrix and mixed
    # precision paths, Muon, recurrent fusion and refresh at bootstrap.
    variants = [
        (0,1,64,16,1,1,"--fp32 --optimizer muon"),
        (0,9,32,32,1,2,"--fp16 --weight-decay .2 --tiles 16x16x16"),
        (1,5,32,32,1,1,"--fp32 --sequential"),
        (1,13,32,48,2,2,"--fp32 --optimizer muon"),
        (1,16,32,64,2,1,"--fp16 --weight-decay .01 --tiles 32x64x64"),
        (1,16,32,16,1,1,"--fp16 --refresh-gae"),
        (1,17,32,16,1,4,"--fp16 --no-pose-cache"),
        (1,255,8,16,1,2,"--fp32 --no-projection"),
        (2,32,64,16,1,2,"--fp32 --tiles 8x8x8"),
        (2,64,16,32,1,1,"--fp16 --encoder objects"),
        (2,256,4,32,1,1,"--fp16"),
        (3,17,16,32,1,1,"--fp32 --encoder objects --refresh-gae --interaction-init"),
        (4,16,8,128,4,2,"--fp16 --rollout-groups 4"),
        (4,33,16,32,1,1,"--fp16 --refresh-gae --no-normalize"),
        (4,16,16,32,1,2,"--fp16 --arch mingru --no-temporal-fusion"),
        (5,21,16,64,1,4,"--fp16 --encoder objects --item-memory"),
        (5,64,8,48,1,2,"--fp32 --encoder objects --item-memory --optimizer muon"),
        (5,16,16,32,2,1,"--fp32 --encoder objects --item-memory --refresh-gae"),
        (5,16,16,32,1,1,"--fp32 --encoder objects --item-memory --tiles 8x32x16"),
        (6,13,32,16,1,1,"--fp16 --refresh-gae --weight-decay .01"),
        (6,32,8,32,1,2,"--fp32 --arch mingru"),
        (8,3,32,32,2,4,"--fp32 --arch mingru --encoder objects"),
        (8,16,64,32,1,1,"--fp16 --history"),
        (8,15,16,32,1,1,"--fp32 --encoder compact --obs first-person"),
        (8,17,8,32,1,1,"--fp16 --encoder compact --obs rgb"),
        (8,63,16,32,1,2,"--fp16 --encoder objects --item-memory"),
        (9,15,16,32,2,2,"--fp32 --optimizer muon"),
        (10,16,16,16,1,1,"--fp32 --arch mingru --history --obs first-person"),
        (15,16,16,16,2,2,"--fp32 --arch mingru --encoder objects --item-memory"),
        (15,7,7,32,1,1,"--fp16 --encoder objects --item-memory --refresh-gae"),
    ]
    for j,(task,e,t,h,n,b,opt) in enumerate(variants,16):
        flags = ["--env","minigrid-"+TASKS[task],"--learners",COUNT,"--seed",SEED+100*j,
                 "--envs-per-learner",e,"--steps-per-learner",3*e*t+1,"--horizon",t,
                 "--epochs",3,"--minibatches",b,"--hidden",h,"--layers",n,"--eval-episodes",9,
                 "--eval-at",e*t+3,*opt.split()]
        yield f"edge-{j}-{TASKS[task]}",flags


def checksum(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def execute(name,flags,tree,*,dump=True,buffers=DUMP):
    result = dict(ok=False)
    with tempfile.TemporaryDirectory() as d:
        dest = Path(d)
        campaign.ROOT = tree
        try:
            n = flags[flags.index("--learners")+1]
            args = [*flags,"--save-dir",dest/"ckpt"]
            if dump:
                args += ["--dump",dest/"buffers"]
            record = campaign.run(io.StringIO(),name,args,dual_clock=True)
            result["rc"] = record.get("rc")
            result["error"] = str(record.get("stderr",record.get("failure",""))).replace(d,"TEMP")
            grouped = io_check(record,dual_clock=True)
            policies = grouped["policy"]
            insist(len(policies)==2*n and all(p["faults"]==0 for p in policies),"checkpoints")
            checkpoints = {f.name:checksum(f) for f in sorted((dest/"ckpt").glob("*.ckpt"))}
            extra = {k:checksum(dest/"buffers"/f"{k}.bin") for k in buffers} if dump else {}
            result["config"] = grouped["config"][0]
            result.update(ok=True,policies=policies,checkpoints=checkpoints,extra=extra,
                          init=signature(grouped["initial"]))
        except Exception:
            result["trace"] = traceback.format_exc().replace(d,"TEMP").replace(str(Path.home()),"~")
        finally:
            campaign.ROOT = ROOT
        return result


def collect(file,reference):
    with output(file) as f:
        emit(f,dict(event="plan",reference=stamp(reference),candidate=stamp(ROOT),host=metadata()))
        for name,flags in matrix():
            before = execute(name+"/before",flags,reference)
            after = execute(name+"/after",flags,ROOT)
            emit(f,dict(name=name,flags=flags,before=before,after=after))
        emit(f,dict(event="end",reference=stamp(reference),candidate=stamp(ROOT),host=metadata()))


def audit(file):
    it = iter(read(file))
    first = next(it)
    cases = 0
    for name,flags in matrix():
        rec = next(it)
        insist(rec["name"]==name and rec["flags"]==flags,"plan",name)
        a,b = rec["before"],rec["after"]
        for arm in (a,b):
            insist(arm["ok"] and arm["rc"]==0,"failed run",name,arm.get("error"),arm.get("trace",""))
            seeds = range(SEED+100*cases,SEED+100*cases+COUNT)
            insist(list(arm["checkpoints"])==[f"seed-{s}.ckpt" for s in seeds],"keys",name)
            order = [s for s in seeds for _ in range(2)] if "--sequential" in flags else list(seeds)*2
            insist([p["seed"] for p in arm["policies"]]==order,"policies",name)
            insist(sorted(arm["extra"])==sorted(DUMP),"buffer list",name)
        insist(signature(a["policies"])==signature(b["policies"]),"metrics",name)
        for k in ("checkpoints","extra","init"):
            insist(a[k]==b[k],"mismatch",name,k)
        cases += 1
    last = next(it)
    insist(first["event"]=="plan" and last["event"]=="end" and next(it,None) is None,"inputs")
    for k in ("reference","candidate"):
        insist(first[k]==last[k],"build changed",k)
    print(f"PASS {cases} configurations, {cases*COUNT} complete checkpoints, "
          f"{2*cases*COUNT} pairs of policy records, {cases*len(DUMP)} gradient, actor and score buffers")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--reference",type=Path,help="Collect a new archive against this built tree")
    opt = cli.parse_args()
    if opt.reference:
        collect(opt.archive,opt.reference.resolve())
    audit(opt.archive)

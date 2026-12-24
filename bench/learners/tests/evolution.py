"""Replay every Protein generation with fresh, uncached single-policy trainers."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from isolation import ROOT, invoke
from search import FIELDS, subset

sys.path.insert(0,str(ROOT/"bench/learners"))
from campaign import metadata
from validate import insist


# Include three different ways to read the immutable feature table.
CASES = {
    "empty-5x5": ["--fp16"],
    "empty-8x8": ["--no-projection","--encoder","objects","--fp32"],
    "empty-16x16": ["--fp16"],
    "memory": ["--arch","mingru","--history","--fp16","--obs","first-person"],
}
COMPARE = ("steps","weight_digest","eval_digest","eval_return","eval_success",
           "train_episodes","grad_norm","entropy","updates","faults")
N, ROUNDS, BUDGET = 4, 3, 2381


def emit(**fields):
    print(json.dumps(fields,sort_keys=True,separators=(",",":"),allow_nan=False),flush=True)


def arguments(task):
    horizon = 64 if task=="empty-16x16" else 16
    base = ["--env","minigrid-"+task,"--seed",11650001,"--steps-per-learner",BUDGET,
            "--hidden",16,"--layers",1,"--envs-per-learner",16,"--horizon",horizon,
            "--epochs",2,"--eval-episodes",11,*CASES[task]]
    sweep = ["--parallel-sweep","--strategy","evolution","--rounds",ROUNDS,
             "--learners",N,"--sweep-optimizers","adamw,muon"]
    return base,sweep


def exercise(task, root):
    root.mkdir()
    pool = root/"population"
    base,sweep = arguments(task)
    events = invoke([*base,*sweep,"--save-dir",pool])
    cfg, = subset(events,"config")
    insist(cfg["pose_cache"] and cfg["project_poses"]==(task in ("empty-5x5","empty-16x16")),task,"mode")
    trials = subset(events,"trial")
    history = subset(events,"lineage")
    insist(len(trials)==N*ROUNDS==len({t["hyper"]["seed"] for t in trials}),task,"seeds")
    insist(len(history)==N*(ROUNDS-1) and not any(r["weights_transferred"] for r in history),
           task,"weight transfer")
    insist(events[-1]["training_decisions"]==N*ROUNDS*BUDGET,task,"decision count")
    emit(task=task,args=base+sweep,config=cfg,lineage=history)
    failures = 0
    for row in trials:
        h = row["hyper"]
        hp_file = root/"one.csv"
        hp_file.write_text(",".join(str(int(h[k])) if isinstance(h[k],bool) else str(h[k]) for k in FIELDS))
        single = root/str(h["seed"])
        fresh = invoke([*base,"--learners",1,"--hyper-file",hp_file,"--no-pose-cache","--save-dir",single])
        insist(not fresh[0]["pose_cache"],task,"reference used lookup")
        policy, = subset(fresh,"policy")
        insist(policy["seed"]==h["seed"],task,"reference seed")
        def metrics(record, directory):
            fields = {k:record[k] for k in COMPARE}
            if row["round"]==ROUNDS-1:
                data = (directory/f'seed-{h["seed"]}.ckpt').read_bytes()
                fields["checkpoint"] = hashlib.sha256(data).hexdigest()
            return fields
        a,b = metrics(row,pool),metrics(policy,single)
        mismatch = sorted(k for k in a if a[k]!=b[k])
        emit(task=task,round=row["round"],trial=row["trial"],hyper=h,search=a,standalone=b,
             different=mismatch)
        failures += bool(mismatch)
    return failures


def audit(file, original=False):
    """Recompute every difference, including discarded generation outcomes."""
    with file.open() as stream:
        rows = iter(map(json.loads,stream))
        info = next(rows)["host"]
        failures = []
        for task in CASES:
            header = next(rows)
            base,sweep = arguments(task)
            insist(header["task"]==task and header["args"]==base+sweep,task,"settings")
            cfg = header["config"]
            insist(cfg["pose_cache"] and cfg["project_poses"]==(task in ("empty-5x5","empty-16x16")),
                   task,"mode")
            lineage = header["lineage"]
            insist(len(lineage)==N*(ROUNDS-1) and all(not x["weights_transferred"] for x in lineage),
                   task,"unexpected lineage")
            ids = set()
            for generation in range(ROUNDS):
                for trial in range(N):
                    entry = next(rows)
                    insist((entry["task"],entry["round"],entry["trial"])==(task,generation,trial),
                           task,"trial order")
                    ids.add(entry["hyper"]["seed"])
                    a,b = entry["search"],entry["standalone"]
                    keys = set(COMPARE)
                    if generation==ROUNDS-1:
                        keys.add("checkpoint")
                    insist(a.keys()==b.keys()==keys and a["steps"]==b["steps"]==BUDGET and
                           a["faults"]==b["faults"]==0 and a["updates"]==b["updates"]>0,task,"fields")
                    mismatch = sorted(k for k in a if a[k]!=b[k])
                    insist(mismatch==entry["different"],task,"reported differences")
                    if mismatch:
                        failures.append((task,generation,trial))
            insist(len(ids)==N*ROUNDS,task,"seed reuse")
        total = len(CASES)*N*ROUNDS
        insist(next(rows)==dict(comparisons=total,mismatches=len(failures)) and next(rows,None) is None,
               "summary")
        if original:
            insist(failures and all(g>0 for _,g,_ in failures),"missing evolution failure")
        else:
            insist(not failures,"corrected evolution mismatch",failures)
        print(f"{file.name} {total} policies, {len(failures)} mismatches")
        return info


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit",type=Path,nargs=2,metavar=("BEFORE","AFTER"))
    opt = parser.parse_args()
    if opt.audit:
        before = audit(opt.audit[0],original=True)
        after = audit(opt.audit[1])
        insist(before["binary"]!=after["binary"] and before["sources"]!=after["sources"],
               "expected distinct engine revisions")
    else:
        emit(host=metadata())
        with tempfile.TemporaryDirectory() as tmp:
            errors = sum(exercise(task,Path(tmp)/task) for task in CASES)
        emit(comparisons=len(CASES)*N*ROUNDS,mismatches=errors)
        insist(not errors,"Evolution differed from standalone",errors)

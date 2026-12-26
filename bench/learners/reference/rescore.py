"""Export frozen FP32 matrices and independently score all policies in Python."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import platform
import struct
import time

import numpy as np

from games import BASE, N, GAMES, TASKS, PIN, insist, read, output, emit, seeds, digest
from policy import make_env, Policy, play

FIELDS = ("obs","encoder","history","item_memory","hidden","layers","arch","actions",
          "inputs","fp16","storage_parameters")
DEFAULT = BASE/"raw"
PART = 64


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def fname(folder,task):
    return folder/(TASKS[task]+".f32.gz")


def tape(folder,task):
    return folder/(TASKS[task]+".jsonl.gz")


def original(task):
    population = next(x for x in read(tape(DEFAULT/"confirm",task)) if x.get("arm")=="population")
    cfg = next(r for r in population["rows"] if r["type"]=="config")
    final = [r for r in population["rows"] if r["type"]=="policy" and r["steps"]==1_000_000]
    insist([r["seed"] for r in final]==list(seeds(task)),"seeds")
    return {k:cfg[k] for k in FIELDS},final


def load_models(folder,task):
    spec = json.loads((folder/"manifest.json").read_text())[TASKS[task]]
    with gzip.open(fname(folder,task),"rb") as f:
        data = f.read()
    cfg = spec["config"]
    insist(sha(data)==spec["sha256"] and spec["seeds"]==list(seeds(task)),"weight file",task)
    return cfg,np.frombuffer(data,"<f4").reshape(N,cfg["storage_parameters"])


def export(ckpt,traces,folder):
    """Training snapshots contain a 64-byte header, Hyper and Stats before FP32 masters."""
    folder.mkdir(parents=True)
    manifest = {}
    for task,label in enumerate(TASKS):
        cfg,final = original(task)
        records = iter(read(tape(traces,task)))
        host,train,checks = next(records),next(records),next(records)
        insist(host["event"]=="machine" and train["ok"] and checks["event"]=="checkpoints",
               "missing reconstruction evidence")
        length = 4*cfg["storage_parameters"]
        buf = bytearray()
        for seed,item in zip(seeds(task),final,strict=True):
            blob = (ckpt/label/f"seed-{seed}.ckpt").read_bytes()
            insist(sha(blob)==checks["sha256"][str(seed)],"checkpoint SHA-256",seed)
            insist(blob[:8]==b"MPIL001\0" and struct.unpack_from("<i",blob,8)[0]==task,"format")
            insist(struct.unpack_from("<I",blob,64)[0]==seed,"seed")
            insist(struct.unpack_from("<I",blob,128)[0]==1_000_000,"step count")
            weights = blob[208:208+length]
            insist(len(weights)==length and digest(weights)==item["weight_digest"],"weights",seed)
            buf.extend(weights)
        with gzip.GzipFile(fname(folder,task),"xb",compresslevel=6,mtime=0) as f:
            f.write(buf)
        manifest[label] = dict(seeds=list(seeds(task)),sha256=sha(buf),config=cfg)
        print("Exported",label,N,"master arrays",flush=True)
    with (folder/"manifest.json").open("x") as f:
        json.dump(manifest,f,sort_keys=True,indent=1)
        f.write("\n")


def score(job):
    """This process only reads the array archive. Action tapes stay outside."""
    task,first,models,out = job
    cfg,w = load_models(models,task)
    env = make_env(task)
    np.seterr(over="raise",invalid="raise",divide="raise")
    out.mkdir(exist_ok=True,parents=True)
    with output(out/f"{first:03}.jsonl.gz") as f:
        emit(f,dict(event="inference",first=first,task=task,pin=PIN,numpy=np.__version__,
                    python=platform.python_version(),public_view="ego" if task==10 else "full"))
        start = time.perf_counter()
        decisions = 0
        for i in range(first,first+PART):
            policy = Policy(cfg,w[i])
            seed = seeds(task)[i]
            for lane in range(GAMES):
                result = play(env,task,cfg,policy,seed,lane)
                decisions += result["steps"]
                emit(f,result)
        emit(f,dict(event="end",decisions=decisions,elapsed_s=time.perf_counter()-start))
    env.close()
    return task,first,decisions


def collect(folder,models,jobs,tasks):
    folder.mkdir(parents=True)
    jobspec = [(task,i,models,folder/TASKS[task]) for i in range(0,N,PART) for task in tasks]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for task,first,n in pool.map(score,jobspec):
            print(TASKS[task],first,n,flush=True)


def episodes(folder,task):
    location = folder/TASKS[task]
    starts = list(range(0,N,PART))
    insist(sorted(f.name for f in location.iterdir())==[f"{i:03}.jsonl.gz" for i in starts],"parts")
    for first in starts:
        records = iter(read(location/f"{first:03}.jsonl.gz"))
        header = next(records)
        insist(header["event"]=="inference" and header["first"]==first and header["task"]==task
               and header["pin"]==PIN,"score archive")
        decisions = 0
        for seed in seeds(task)[first:first+PART]:
            for lane in range(GAMES):
                r = next(records)
                insist(r["seed"]==seed and r["episode"]==lane and
                       len(r["actions"])==r["steps"]>0 and (r["terminated"] or r["truncated"]),
                       "invalid episode",task,seed,lane)
                decisions += r["steps"]
                yield r
        end = next(records)
        insist(end["event"]=="end" and end["decisions"]==decisions and end["elapsed_s"]>0
               and next(records,None) is None,"end of part")


def changes(gpu,cpu):
    for i,(a,b) in enumerate(zip(gpu["actions"],cpu["actions"])):
        if a!=b:
            return i
    insist(gpu["steps"]==cpu["steps"],"first boundary differs with identical actions",cpu)
    for k in ("reward","terminated","truncated"):
        insist(gpu[k]==cpu[k],"same actions, different outcome",k,cpu)
    return None


def check(task,models,folder,traces,diagnose):
    cfg,weights = load_models(models,task)
    setup,final = original(task)
    insist(cfg==setup,"recipe")
    gpu = iter(read(tape(traces,task)))
    host,train,models_,trace = [next(gpu) for _ in range(4)]
    insist(train["ok"] and trace["ok"] and models_["event"]=="checkpoints","bad trace")
    cpu = iter(episodes(folder,task))
    env = make_env(task) if diagnose else None
    mismatches = []
    results = []
    for i,seed in enumerate(seeds(task)):
        insist(digest(weights[i].tobytes())==final[i]["weight_digest"],"master digest",seed)
        rewards,masks = [],[]
        scores = bytearray()
        for lane in range(GAMES):
            a,b = next(gpu),next(cpu)
            insist(a["seed"]==b["seed"]==seed and a["episode"]==b["episode"]==lane,"pairing",seed)
            insist(all("0"<=x<str(cfg["actions"]) for x in b["actions"]),"illegal action",seed,lane)
            bad = changes(a,b)
            if bad is not None:
                item = dict(seed=seed,lane=lane,at=bad+1,metal=int(a["actions"][bad]),
                            reference=int(b["actions"][bad]),metal_score=a["reward"],cpu_score=b["reward"],
                            metal_steps=a["steps"],cpu_steps=b["steps"])
                if diagnose:
                    detail = play(env,task,cfg,Policy(cfg,weights[i]),seed,lane,stop_at=bad)
                    insist(detail["cpu"]==item["reference"],"divergence replay",item)
                    item.update(detail)
                mismatches.append(item)
            scores.extend(struct.pack("<fiii",a["reward"],a["steps"],a["result"],0))
            rewards.append([b["reward"],b["reward"]>0,a["reward"],a["reward"]>0])
            masks.append([a["actions"]!=b["actions"],a["reward"]!=b["reward"],
                          (a["reward"]>0)!=(b["reward"]>0),a["steps"],b["steps"]])
        insist(digest(scores)==final[i]["eval_digest"],"original evaluation digest",seed)
        results.append((np.mean(rewards,axis=0),np.sum(masks,axis=0)))
    insist(next(cpu,None) is None and next(gpu)["binary"]==host["binary"] and next(gpu,None) is None,
           "archive length")
    if env is not None:
        env.close()
    return np.array([x[0] for x in results]),np.array([x[1] for x in results]),mismatches


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("export","score","check","diagnose"))
    p.add_argument("--models",type=Path,default=DEFAULT/"masters")
    p.add_argument("--traces",type=Path,default=DEFAULT/"farama-actions")
    p.add_argument("--out",type=Path,default=DEFAULT/"cpu-episodes")
    p.add_argument("--checkpoint-dir",type=Path)
    p.add_argument("--jobs",type=int,default=1)
    p.add_argument("--tasks",type=int,nargs="+",default=list(range(16)),choices=range(16))
    p.add_argument("--details",type=Path)
    p.add_argument("--report",type=Path)
    a = p.parse_args()
    insist(len(set(a.tasks))==len(a.tasks) and N%PART==0,"shards")
    if a.mode=="export":
        insist(a.checkpoint_dir and a.tasks==list(range(16)),"complete checkpoints required")
        export(a.checkpoint_dir,a.traces,a.models)
    elif a.mode=="score":
        collect(a.out,a.models,a.jobs,a.tasks)
    else:
        import precision_report
        diagnose = a.mode=="diagnose"
        if diagnose:
            insist(a.details is not None,"new --details file required")
        rows = {}
        details = {}
        for task in a.tasks:
            vals,flags,details[TASKS[task]] = check(task,a.models,a.out,a.traces,diagnose)
            print(TASKS[task],"changed tapes, rewards, wins and total GPU/CPU steps",flags.sum(0),flush=True)
            rows[task] = precision_report.metrics(task,vals,flags)
        if a.details and diagnose:
            with a.details.open("x") as f:
                json.dump(details,f,indent=1,sort_keys=True,allow_nan=False)
                f.write("\n")
        if a.details and not diagnose:
            ref = json.loads(a.details.read_text())
            for t in details:
                for old,new in zip(ref[t],details[t],strict=True):
                    insist(all(old[k]==v for k,v in new.items()),"first difference",new)
        if a.report:
            with a.report.open("x") as f:
                f.write(precision_report.report(rows))

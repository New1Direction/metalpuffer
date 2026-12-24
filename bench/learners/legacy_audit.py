#!/usr/bin/env python3
"""Verify all paired original/feature runs including each Breakout policy and game."""
import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import random
from statistics import mean,median
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"flash_regression"))
import audit as flash
from run import require
sys.path.insert(0,str(HERE.parent/"learning"))
import run_one
from run_one import evaluate


def schedule():
    g = random.Random(11721)
    pairs = []
    for key,count,first in [("A",48,274001),("B",48,274001),("C",30,275001)]:
        flips = ["original","feature"]*(count//2)
        g.shuffle(flips)
        for i,side in enumerate(flips):
            other = "original" if side=="feature" else "feature"
            pairs.append([[key,first+i,side],[key,first+i,other]])
    g.shuffle(pairs)
    return [item for pair in pairs for item in pair]


def folder(job):
    return f"{job[0]}{job[1]}-{job[2]}"


def recipe(seed,arm,name):
    args,env,_ = run_one.command("gpu-short",seed,Path("$OUT")/name)
    args[0] = "$"+("ORIGINAL" if arm=="original" else "REPO")+"/metalpuffer"
    args = [arg.replace(str(run_one.ROOT),"$REPO") for arg in args]
    return dict(argv=args,cwd="$REPO",MP_NO_PSO_CACHE=1,workers=10,dynamic=True,
                eval_seed=7_000_000+seed,preset="gpu-short",**env)


def bundle(root,destination):
    root = root.resolve()
    plan = json.loads((root/"plan.json").read_text())
    with zipfile.ZipFile(destination,"x",compression=zipfile.ZIP_DEFLATED) as archive:
        for f in ["plan.json","results.jsonl"]:
            archive.write(root/f,f)
        for job in schedule():
            name = folder(job)
            files = ["train.jsonl","process.log"]
            if job[0]=="C":
                files += ["net.mpw","episodes.csv.gz","command.json"]
            for f in files:
                item = root/name/f
                if not item.is_file():
                    continue
                data = item.read_bytes()
                if f=="command.json":
                    cmd = json.loads(data)
                    binary = Path(cmd["argv"][0])
                    require(hashlib.sha256(binary.read_bytes()).hexdigest()==plan["hashes"][job[2]],"binary changed")
                    cmd["argv"][0] = "$"+("ORIGINAL" if job[2]=="original" else "REPO")+"/metalpuffer"
                    data = (json.dumps(cmd,sort_keys=True,indent=2)+"\n").encode()
                if f in ("process.log","command.json"):
                    for value,replacement in [(root,"$OUT"),(HERE.parents[1],"$REPO"),(Path.home(),"$HOME")]:
                        data = data.replace(str(value).encode(),replacement.encode())
                archive.writestr(name+"/"+f,data)


def breakout_metrics(scores,job,item,samples,read,crosscheck):
    game,seed,arm = job
    require(json.loads(read("command.json"))==recipe(seed,arm,folder(job)),"Breakout preset or scheduling changed")
    require(item["engine_s"]==samples[-1]["elapsed_s"] and item["sps"]==samples[-1]["sps"],"training clock")
    require(len(samples)==run_one.ROLLOUTS["gpu-short"],"Breakout budget")
    require(item["training_seed"]==seed and item["seed"]==seed+7_000_000,"Breakout seed")
    require(item["episodes"]==1024 and item["layers"]==1 and item["hidden"]==32,"Breakout shapes")
    for file,key in [("episodes.csv.gz","episode_sha256"),("net.mpw","mpw_sha256")]:
        require(hashlib.sha256(read(file)).hexdigest()==item[key],"Breakout file hash")
    text = gzip.decompress(read("episodes.csv.gz")).decode()
    games = evaluate.parse(io.StringIO(text))
    for key,value in evaluate.summarize(games,1024).items():
        require(item[key]==value,"Breakout score or episode count")
    t0,t1,t2 = item["ticks"]
    require(t0<t1<t2 and item["launch_to_exit_s"]==(t1-t0)/1e9
            and item["launch_to_score_s"]==(t2-t0)/1e9,"Breakout clock")
    if crosscheck:
        # Outside the timing study. Use the historical four-worker execution
        # and its unmodified, unsplit reference on every archived export.
        run_one.select(4,False)
        with tempfile.TemporaryDirectory() as d:
            model = Path(d)/"net.mpw"
            model.write_bytes(read("net.mpw"))
            check = Path(d)/"episodes.csv.gz"
            reloaded = evaluate.score(f"mpw:{model}",item["seed"],1024,layers=1,
                                      output=check,crosscheck=True)
            equal = check.read_bytes()==read("episodes.csv.gz")
            row = dict(arm=arm,training_seed=seed,model_sha256=item["mpw_sha256"],identical=equal,**reloaded)
            print(json.dumps(row,sort_keys=True,allow_nan=False),file=crosscheck,flush=True)
            require(equal and reloaded["original_identical"],"episode bytes or original mismatch")
    scores[arm][seed] = item


def verify(zipfile_path,crosscheck=None):
    scores = {"original":{},"feature":{}}
    rows = []
    with zipfile.ZipFile(zipfile_path) as z:
        plan = json.loads(z.read("plan.json"))
        require(len(z.namelist())==len(set(z.namelist())),"duplicate archive member")
        require(plan["jobs"]==schedule(),"schedule")
        require(plan["hashes"]["original"]!=plan["hashes"]["feature"],"same binary")
        entries = list(map(json.loads,z.read("results.jsonl").splitlines()))
        for job,item in zip(plan["jobs"],entries,strict=True):
            game,seed,arm = job
            require(item.get("rc")==0 and not item.get("error"),"failed run")
            require(game==item["game"] and arm==item["arm"],"arm or game")
            name = folder(job)
            def read(filename):
                return z.read(name+"/"+filename)
            require(b"NaNs=NO" in read("process.log"),"numerical failure")
            metrics = read("train.jsonl")
            require(hashlib.sha256(metrics).hexdigest()==item["metrics_sha256"],"trainer log hash")
            samples = list(map(json.loads,metrics.splitlines()))
            stride = 16384 if game=="C" else flash.STEPS[game]
            require(all(r["iter"]==i and r["steps"]==stride*i and all(math.isfinite(v)
                        for v in r.values()) for i,r in enumerate(samples,1)),"trainer steps")
            require(samples[-1]["steps"]==item["steps"],"total steps")
            if game=="C":
                breakout_metrics(scores,job,item,samples,read,crosscheck)
                continue
            require(len(samples)==flash.ITERS[game] and item["seed"]==seed,"Flash budget or seed")
            require(samples[-1]==item["last"] and all(r.keys()==flash.LOG_SCHEMA[game] for r in samples),
                    "Flash metrics schema or final record")
            require(item["flags"]==flash.flags(game)+["--seed",str(seed),"--log","train.jsonl"],
                    "changed Flash settings")
            summary = flash.parse_out(zipfile.Path(z,name+"/process.log"))
            require(summary["sps"]==item["sps"] and summary["trained_sps"]==item["trained"]
                    and summary["ret"]==item["ret"] and
                    abs(summary["ret"]-samples[-1]["ep_return"])<.00051 and
                    abs(summary["sps"]-samples[-1]["sps"])<=.51 and
                    abs(summary["trained_sps"]-samples[-1]["trained_sps"])<=.51,"Flash summary")
            rows.append(dict(game=game,seed=seed,side="before" if arm=="original" else "after",
                             sps=item["sps"],trained_sps=item["trained"],logged_return=item["ret"],
                             elo=summary["elo"]))
    result = flash.describe(rows)
    a,b = scores.values()
    require(sorted(a)==sorted(b)==list(range(275001,275031)),"pairing")
    reference = {}
    for arm,group in scores.items():
        summary = {k:median(r[k] for r in group.values()) for k in
                   ["launch_to_score_s","launch_to_exit_s","cpu_seconds","sps","engine_s","score"]}
        summary.update(mean_score=mean(r["score"] for r in group.values()),
                       passed=sum(r["score"]>700 for r in group.values()))
        reference[arm] = summary
    for k in ("mpw_sha256","episode_sha256","score"):
        reference[k+"_matches"] = sum(a[i][k]==b[i][k] for i in a)
    reference.update(score_delta=mean(b[i]["score"]-a[i]["score"] for i in a),
                     sps_ratio=reference["feature"]["sps"]/reference["original"]["sps"],
                     elapsed_ratio=reference["feature"]["launch_to_score_s"]/reference["original"]["launch_to_score_s"])
    result.update(C=reference,commit=plan["commit"],hashes=plan["hashes"])
    return result


def checked_exports(archive,records):
    with zipfile.ZipFile(archive) as z:
        results = [r for r in map(json.loads,z.read("results.jsonl").splitlines()) if r["game"]=="C"]
    with records.open() as f:
        rows = list(map(json.loads,f))
    require(len(rows)==len(results)==60,"crosscheck count")
    for r,q in zip(rows,results):
        require(r["identical"] and r["original_identical"] and r["cpu_seconds"]>0
                and r["model_sha256"]==q["mpw_sha256"],"replay outcome")
        for k in ("training_seed","seed","arm","score","episodes","episode_sha256",
                  "frames","decisions","truncated","hidden","layers","maximum","minimum","score_sd"):
            require(r[k]==q[k],"Breakout replay "+k)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--pack",type=Path,help="newly completed legacy.py paired run folder")
    p.add_argument("--json",type=Path)
    check = p.add_mutually_exclusive_group()
    check.add_argument("--crosscheck",type=Path,help="Re-evaluate all 60 archived policies and write the results")
    check.add_argument("--replays",type=Path,help="Verify archived crosschecks")
    args = p.parse_args()
    if args.pack:
        bundle(args.pack,args.archive)
    if args.crosscheck:
        with args.crosscheck.open("x") as f:
            report = verify(args.archive,f)
        checked_exports(args.archive,args.crosscheck)
        print("PASS four-worker and original CPU evaluator comparisons on all 60 paired exports")
    else:
        report = verify(args.archive)
        if args.replays:
            checked_exports(args.archive,args.replays)
    data = json.dumps(report,indent=2,sort_keys=True,allow_nan=False)
    if args.json:
        with args.json.open("x") as f:
            print(data,file=f)
    print(data)

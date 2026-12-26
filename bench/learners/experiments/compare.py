"""Compare executable trees on identical recorded training commands, one GPU at a time."""
import argparse
import collections
import hashlib
import io
import json
import math
from pathlib import Path
import random
from statistics import median
import sys
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import campaign
from campaign import TASKS, output, read, metadata, emit
from release import recipe, replace
from validate import io_check, insist

ROOT = campaign.ROOT
RECIPES = ("release","large","large-direct","direct","features","float","single-pass","h32","objects")


def configuration(case):
    name,_,variant = case.partition("/")
    if name not in TASKS or variant and variant not in RECIPES:
        raise ValueError(case)
    return TASKS.index(name),variant or "release"


def arguments(job):
    task,variant = configuration(job["case"])
    # Replace only the measurement schedule, preserving the actual recipe.
    if variant=="objects":
        from navix_compare.bridge import metal_options
        ids = range(job["seed"],job["seed"]+job["n"])
        args = metal_options(task,ids,1_000_000,True)
    else:
        args = recipe(task,job["seed"],job["n"],variant)
        if variant=="h32":
            replace(args,"--hidden",32)
        pos = args.index("--eval-at")
        del args[pos:pos+2]
    replace(args,"--steps-per-learner",job["steps"])
    replace(args,"--eval-episodes",16)
    if not job["rep"]:
        args.append("--profile")
    return args


def design(cases,variants,steps,repeats,n):
    order = list(variants)
    insist(len(order)>=2 and len(set(order))==len(order),"need distinct alternatives")
    insist(len(set(cases))==len(cases) and 1<=repeats<=14 and 1<=n<=512,"case plan")
    rng = random.Random(52091)
    for case in cases:
        task,variant = configuration(case)
        shift = rng.randrange(len(order))
        for rep in range(repeats+1):
            # Alternate order for two arms, balanced rotations for more.
            if rep%len(order)==1:
                rng.shuffle(order)
            k = (shift+rep)%len(order)
            for arm in order[k:]+order[:k]:
                yield dict(case=case,rep=rep,arm=arm,n=n,steps=8192 if not rep else steps,
                           seed=3_620_001+task*8192+512*rep)


def stamp(root):
    files = [root/"metalpuffer",root/"Makefile"]
    for sub in ("shaders/learners","envs/minigrid","src/learners"):
        files.extend(f for f in sorted((root/sub).iterdir()) if f.suffix in (".h",".hpp",".mm",".metal"))
    return {str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def signature(policies):
    stable = [{k:v for k,v in p.items() if k not in ("train_s","evaluation_s")} for p in policies]
    return hashlib.sha256(json.dumps(stable,sort_keys=True,allow_nan=False).encode()).hexdigest()


def inspect(record):
    g = io_check(record,dual_clock=True)
    s,interval = g["summary"][0],g["interval"][0]
    c = g["config"][0]
    job = record["job"]
    n = job["n"]
    insist(len(g["interval"])==1 and c["learners"]==n and c["envs"]==16,"cohort")
    insist(c["steps"]==job["steps"] and c["episodes"]==16 and c["mode"]=="train","recipe")
    insist(c["profile"]==(not job["rep"]) and c["sequential"] is False,"mode")
    samples = n*job["steps"]
    insist(samples==s["samples"]==s["training_decisions"]==s["environment_decisions"],"work")
    insist(s["gradient_samples"]==samples*c["epochs"],"PPO reuse")
    insist(s["optimizer_updates"]==n*c["epochs"]*math.ceil(job["steps"]/(16*c["horizon"])),"updates")
    a,b = interval["uptime_from_ns"],interval["uptime_done_ns"]
    insist(record["uptime_launch_ns"]<=a<b<=record["uptime_exit_ns"] and
           abs(s["train_s"]-(b-a)*1.e-9)<=.001,"clocks")
    return g


def execute(job,root):
    campaign.ROOT = root
    try:
        rec = campaign.run(io.StringIO(),f'{job["case"]}-{job["arm"]}-{job["rep"]}',
                           arguments(job),extra=dict(job=job),dual_clock=True)
    finally:
        campaign.ROOT = ROOT
    try:
        g = inspect(rec)
        seeds = list(range(job["seed"],job["seed"]+job["n"]))
        insist([x["hyper"]["seed"] for x in g["initial"]]==seeds,"initialization")
        insist([x["seed"] for x in g["policy"]]==seeds,"seeds")
        insist(all(x["steps"]==job["steps"] and x["eval_episodes"]==16 and not x["faults"]
                   for x in g["policy"]),"policies")
        rec["signatures"] = [signature(g[key]) for key in ("initial","policy")]
        rec["digests"] = [[p["weight_digest"],p["eval_digest"]] for p in g["policy"]]
        rec["rows"] = [r for r in rec["rows"] if r["type"] not in ("initial","policy")]
    except Exception:
        rec.update(ok=False,diagnostic=traceback.format_exc().replace(str(Path.home()),"~"))
    return rec


def collect(opt):
    paths = {}
    for variant in opt.variants:
        key,sep,folder = variant.partition("=")
        insist(sep and key and key not in paths and folder,"expected NAME=DIRECTORY",variant)
        paths[key] = Path(folder).resolve()
    spec = dict(cases=opt.cases,variants=list(paths),steps=opt.steps,repeats=opt.repeats,n=opt.n)
    jobs = list(design(**spec))
    with output(opt.output) as f:
        first = {key:stamp(root) for key,root in paths.items()}
        emit(f,dict(event="design",spec=spec,files=first,host=metadata()))
        for job in jobs:
            rec = execute(job,paths[job["arm"]])
            emit(f,rec)
            if not rec["ok"]:
                break
        last = {key:stamp(root) for key,root in paths.items()}
        emit(f,dict(event="end",files=last,host=metadata()))
    return opt.output


def summary(source,verbose=True):
    it = iter(read(source))
    plan = next(it)
    spec = plan["spec"]
    arms = spec["variants"]
    data = collections.defaultdict(dict)
    end = 0
    for job in design(**spec):
        r = next(it)
        insist(r.get("ok"),r.get("label"),r.get("stderr"),r.get("diagnostic"))
        insist(r["job"]==job and r["launch_ns"]>end,"invalid order")
        end = r["exit_ns"]
        insist(r["cmd"]==["./metalpuffer",*map(str,arguments(job)),"--jsonl","-"],"flags")
        g = inspect(r)
        insist(len(r["digests"])==spec["n"]==len({w for w,e in r["digests"]}),"digests")
        s = g["summary"][0]
        stages = {z["kernel"]:z["gpu_s"] for z in g["stage"]}
        data[job["case"],job["arm"]][job["rep"]] = dict(
            signature=r["signatures"],models=r["digests"],sps=s["sps"],exit_s=r["process_s"],
            gpu=stages)
    after = next(it)
    insist(after["event"]=="end" and after["files"]==plan["files"] and next(it,None) is None,"inputs")
    report = []
    for case in spec["cases"]:
        base = data[case,arms[0]]
        reps = list(range(1,spec["repeats"]+1))
        for arm in arms[1:]:
            trial = data[case,arm]
            gains = [trial[i]["sps"]/base[i]["sps"]-1 for i in reps]
            differences = [i for i in base if base[i]["signature"]!=trial[i]["signature"] or
                           base[i]["models"]!=trial[i]["models"]]
            wins = sum(v>0 for v in gains)
            def stat(d,key):
                return median(d[i][key] for i in reps)
            item = dict(case=case,control=arms[0],candidate=arm,spec=spec,baseline_mps=stat(base,"sps")/1e6,
                        trial_mps=stat(trial,"sps")/1e6,median_gain=median(gains),gains=gains,
                        faster=wins,baseline_wall=stat(base,"exit_s"),trial_wall=stat(trial,"exit_s"),
                        differences=differences,baseline_gpu=base[0]["gpu"],trial_gpu=trial[0]["gpu"],
                        eligible=not differences and len(reps)>=8 and wins/len(reps)>=.75 and median(gains)>.03)
            report.append(item)
            if verbose:
                print(f'{case:25} {arm:14} {item["baseline_mps"]:7.2f} to {item["trial_mps"]:7.2f} M/s '
                      f'{median(gains):+.2%} {wins}/{len(gains)} faster, drift {differences}')
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode",required=True)
    run = modes.add_parser("run")
    run.add_argument("output",type=Path)
    run.add_argument("variants",nargs="+",metavar="LABEL=DIRECTORY")
    run.add_argument("--cases",nargs="+",required=True)
    run.add_argument("--steps",type=int,default=32_768)
    run.add_argument("--repeats",type=int,default=8)
    run.add_argument("--n",type=int,default=512)
    modes.add_parser("check").add_argument("source",type=Path)
    args = cli.parse_args()
    results = summary(collect(args) if args.mode=="run" else args.source)
    if any(r["differences"] for r in results):
        sys.exit("Candidate drift retained")

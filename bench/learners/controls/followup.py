"""Additional paired samples at 1M on the two unresolved full-board tasks."""
import argparse
import json
import math
from pathlib import Path
import random
from statistics import median

import numpy as np

import population as experiment
from population import BASE, EPISODES, LIMIT, PIN, TASKS, digest, insist, qualification
from population_audit import compare, details, starting, stats
from tables import LABELS, ci, num, pct, row, table

BLOCKS = {3:12,5:4}
BUDGET = 1_000_000
N = 512
ARMS = {"metal":"Metal","matched":"JAX"}
FILES = experiment.FILES + ("FOLLOWUP_PLAN.md","followup.py","population_audit.py")


def size():
    for t,count in BLOCKS.items():
        scores = []
        for arm in ARMS:
            filename = BASE/"raw/population"/f"{TASKS[t]}-{BUDGET}-0-{arm}.npz"
            with np.load(filename,allow_pickle=False) as data:
                scores.append(data["reward"].astype(float))
        x,y = scores
        insist(x.shape==y.shape==(N,EPISODES),"planning cohort")
        wins = float(((x>0).mean(1)-(y>0).mean(1)).std(ddof=1))
        relative = float((x.mean(1)/x.mean()-y.mean(1)/y.mean()).std(ddof=1))
        planned = math.ceil(((1.96+.842)*max(wins,relative)/.02)**2)
        insist(count==math.ceil(planned/N),"group count")
        print(TASKS[t],f"SD {wins:.5f}, {relative:.5f}",planned,"->",count*N,"fresh pairs")


def schedule():
    blocks = [(t,b) for t,n in BLOCKS.items() for b in range(n)]
    random.Random(13_001_701).shuffle(blocks)
    seen = {t:0 for t in BLOCKS}
    for t,b in blocks:
        order = list(ARMS)
        if (seen[t]+(t==5))%2:
            order.reverse()
        seen[t] += 1
        for arm in order:
            yield dict(task=t,budget=BUDGET,engine=arm,learners=N,seed=13_000_001+10_000*t+b*N,
                       block=b,warm=False,objects=True,packed=arm=="matched",
                       label=f"{TASKS[t]}-{BUDGET}-{b}-{arm}")


def initial_jobs(jobs):
    seeds = set()
    controls = []
    for first,second in zip(jobs[::2],jobs[1::2],strict=True):
        t,b = first["task"],first["block"]
        insist({first["engine"],second["engine"]}==set(ARMS) and all(
               first[k]==second[k] for k in ("task","budget","seed","learners","block")),
               "unpaired block")
        group = set(range(first["seed"],first["seed"]+N))
        insist(not seeds.intersection(group),"overlapping seeds")
        seeds.update(group)
        controls.append((f"initial-{t}-{b}.npz",first))
    for t,n in BLOCKS.items():
        insist({j["block"] for j in jobs if j["task"]==t}==set(range(n)),"missing block")
        for arm in ARMS:
            insist(sum(j["engine"]==arm and j["task"]==t for j in jobs[::2])==n//2,"unbalanced order")
    insist(len(seeds)==N*sum(BLOCKS.values()),"total seeds")
    return controls


def audit(folder,where):
    manifest = json.loads((folder/"plan.json").read_text())
    jobs = list(schedule())
    initials = initial_jobs(jobs)
    insist(manifest["schedule"]==jobs and manifest["navix"]==PIN and manifest["timeout"]==LIMIT
           and not manifest["pilot"] and manifest["platforms"]=="cpu","protocol change")
    insist(manifest["qualification"]==qualification(where),"unqualified logging")
    post = json.loads((folder/"end.json").read_text())
    insist(all(post[k]==manifest["host"][k] for k in ("sources","binary")),"build changed")
    expected = {"plan.json","end.json"} | {name for name,_ in initials}
    expected |= {j["label"]+ext for j in jobs for ext in (".npz",".jsonl.gz")}
    insist(expected=={f.name for f in folder.iterdir()},"missing or additional file")
    baseline = {(j["task"],j["block"]):starting(folder,j,name) for name,j in initials}
    records,metrics = [],{}
    previous = 0
    weights = {k:set() for k in ARMS}
    for job in jobs:
        r,x,start,end = details(folder,job,True)
        insist(previous<start,"overlap")
        previous = end
        arm = job["engine"]
        with np.load(folder/(job["label"]+".npz"),allow_pickle=False) as data:
            keys = set(map(digest,data["weights"]))
        insist(len(keys)==N and not keys.intersection(weights[arm]),"duplicate trained model")
        weights[arm].update(keys)
        metrics[job["task"],job["block"],arm] = x
        records.append(r)
        print("replayed",job["label"],flush=True)
    results = {}
    for t,n in BLOCKS.items():
        before = {k:np.vstack([baseline[t,i][k] for i in range(n)]) for k in ("initial","uniform")}
        after = {k:np.vstack([metrics[t,i,k] for i in range(n)]) for k in ARMS}
        insist(all(a.shape==(N*n,2) for a in (*before.values(),*after.values())),"outcome rows")
        comparison = compare(after["metal"],after["matched"],before,t,BUDGET,13_004_001+t)
        results[t] = dict(comparison=comparison,outcomes={k:stats(v) for k,v in (before|after).items()})
    return dict(records=records,results=results,games=N*len(jobs)*EPISODES,
                control_games=N*len(initials)*2*EPISODES)


def report(data):
    lines = ["# More independent seed pairs for the two uncertain 1M comparisons","",
             "[Follow-up design](FOLLOWUP_PLAN.md) · [First results](POPULATION.md) · "
             "[Run manifest](../raw/followup/plan.json) · [Reproduction](README.md#additional-seed-pairs)","",
             "DoorKey and KeyCorridor were inconclusive for MetalPuffer against NAVIX in the "
             "first 512-pair comparison. These estimates use only new seeds. Neither this "
             "follow-up nor the preceding comparison changes the separate standalone "
             "[learning study](../QUALITY.md). Both use the matched full-board FP32 "
             "workload and the same 1M schedule on the base Apple M4. NAVIX runs on "
             "CPU JAX with a callback for the common games. MetalPuffer uses the GPU. "
             "No A100 comparison follows from this experiment.","",
             f'The second CPU replay checked all **{data["games"]:,} held-out games** from '
             f'the trained models and {data["control_games"]:,} uniform and initial games. '
             "The same 100 episode seeds apply to each corresponding pair of exports. "
             "Action sampling during training differs between implementations.","",
             "## Paired non-inferiority","",
             "Each row tests the specified path against the other. Success differences "
             "are in percentage points. Use the lower bounds of two-sided 95% intervals "
             "from 20,000 resamples of complete paired policies. Require at least −2 points "
             "and a return ratio of at least 0.98, with the same absolute gates as before. "
             "The comparisons are individual and both directions are reported.",""]
    lines += table("Task|Pairs|Path|Win difference|95% CI|Return ratio|95% CI|Result")
    for t,n in BLOCKS.items():
        for arm,label in ARMS.items():
            q = data["results"][t]["comparison"][arm]
            bounds = q["intervals"]
            lines.append(row(LABELS[t],f"{n*N:,}",label,num(q["difference"]*100,3),
                             ci(bounds["success_difference"],100,3),num(q["ratio"],4),
                             ci(bounds["return_ratio"],1,4),q["result"]))
    lines += ["","## Per-policy outcomes","",
              "The two engines share the control policies. Each group contains 512 distinct "
              "policies and 8,192 training environments. The bottom decile is ranked for "
              "each metric separately. All seeds, including zero wins, enter the analysis.",""]
    lines += table("Task|Path|Target|Wins|Bottom 10% wins|Zero wins|Mean return|Median|SD|Bottom 10%")
    for t in BLOCKS:
        summary = data["results"][t]
        for k,label in ({"uniform":"Uniform","initial":"Initial"}|ARMS).items():
            r = summary["outcomes"][k]
            w,v = r["wins"],r["reward"]
            lines.append(row(LABELS[t],label,pct(summary["comparison"]["goal"]),pct(w["mean"]),
                             pct(w["worst_decile"]),r["zero"],*[num(v[field],4)
                             for field in ("mean","median","sd","worst_decile")]))
    lines += ["","## Repeated timings","",
              "Each process completes 512 million decisions and 1,280,000 optimizer updates. "
              "Each group is timed once on a used system. Durations in seconds are medians "
              "over whole processes. The range includes every training process. "
              "Verified includes process launch, training, export and the CPU score. "
              "See [timing details](POPULATION.md#timing-and-throughput).",""]
    lines += table("Task|Path|Groups|Train s|Range|Million/s|Exit s|Verified s")
    for t,n in BLOCKS.items():
        for k,label in ARMS.items():
            group = [r for r in data["records"] if r["task"]==t and r["mode"]==k]
            insist(len(group)==n,"missing timing")
            times = [r["train_s"] for r in group]
            lines.append(row(LABELS[t],label,n,num(median(times),3),f"{min(times):.3f}–{max(times):.3f}",
                             num(median(r["sps"] for r in group)/1e6,3),
                             num(median(r["launch_to_exit_s"] for r in group),3),
                             num(median(r["through_score_s"] for r in group),3)))
    lines += ["","## All groups in collection order","",
              "Clock links point to the process and sensor logs. Score links include all "
              "trained weights and game-level results.",""]
    lines += table("Task|First seed|Path|Train s|Wins|Mean return|Max pressure|System swap-outs")
    for j,r in zip(schedule(),data["records"],strict=True):
        prefix = "../raw/followup/"+j["label"]
        lines.append(row(LABELS[j["task"]],j["seed"],ARMS[j["engine"]],
                         f'[{r["train_s"]:.3f}]({prefix}.jsonl.gz)',f'[{pct(r["success"])}]({prefix}.npz)',
                         num(r["mean_return"],4),r["max_pressure"],r["system_swapouts"]))
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode",required=True)
    modes.add_parser("size")
    start = modes.add_parser("collect")
    start.add_argument("dest",type=Path)
    start.add_argument("--power",action="store_true")
    start.set_defaults(pilot=False)
    check = modes.add_parser("audit")
    check.add_argument("dest",type=Path)
    check.add_argument("report",type=Path)
    check.add_argument("--json",type=Path)
    for cli in (start,check):
        cli.add_argument("--qualification",type=Path,default=BASE/"raw/matched-memory")
    args = p.parse_args()
    if args.mode=="size":
        size()
        print("Scheduled",len(initial_jobs(list(schedule()))),"pairs of processes")
    elif args.mode=="collect":
        jobs = list(schedule())
        experiment.collect(args,jobs,initial_jobs(jobs),FILES)
    else:
        data = audit(args.dest,args.qualification)
        if args.json:
            with args.json.open("x") as out:
                print(json.dumps(data,allow_nan=False,sort_keys=True),file=out)
        with args.report.open("x") as out:
            out.write(report(data))
        print("PASS",len(data["records"]),"processes,",data["games"],"trained games,",data["control_games"],"control games")

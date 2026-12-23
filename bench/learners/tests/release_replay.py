"""Check the shipping trainer against the recorded pre-correction population launches.

Reusing the registered seeds gives a deterministic regression test. No
observation in this file adds an independent pair to the quality study.
"""
import argparse
import json
from pathlib import Path
import sys

B = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(B))
from campaign import TASKS, emit, metadata, output, read, run
from quality import FILE, N, ORDER, POINTS, trials
from validate import insist, validate


def schedule():
    recipes = json.loads(FILE.read_text())
    for i in ORDER:
        matches = [(seq,spec) for seq,spec in enumerate(trials(recipes,i,"confirm"))
                   if spec[0]=="population"]
        (seq,spec), = matches
        yield i,seq,spec


def collect(file):
    with output(file) as f:
        emit(f,metadata())
        for i,seq,(arm,cmd) in schedule():
            row = run(f,f"{arm}-{TASKS[i]}-{seq}",cmd,extra=dict(arm=arm,sequence=seq,task=i),
                      timeout=360,dual_clock=True)
            insist(row["ok"],"failed command retained",i)
        emit(f,metadata())


def audit(file,reference):
    entries = iter(read(file))
    first = next(entries)
    last = poses = models = points = 0
    for i,seq,spec in schedule():
        row = next(entries)
        insist(row["label"]==f"population-{TASKS[i]}-{seq}" and row["launch_ns"]>last,
               "process order",i)
        last = row["exit_ns"]
        archive = read(reference/(TASKS[i]+".jsonl.gz"))
        info = next(archive)
        insist(info["event"]=="machine" and info["sources"]!=first["sources"],
               "expected distinct reference revision",i)
        old, = (r for r in archive if r.get("arm")=="population")
        fresh,initial,policy = validate(row,i,seq,spec)
        original,pre,baseline = validate(old,i,seq,spec)
        insist(fresh["config"]==original["config"] and fresh["initial"]==original["initial"],
               "configuration or initial state",i)
        insist(initial==pre and len(initial)==N and policy.keys()==baseline.keys(),"population order",i)
        cached = fresh["config"][0]["pose_cache"]
        insist(cached==(i in (0,1,2,10)),"cache coverage",i)
        poses += int(cached)
        for key,a in policy.items():
            b = baseline[key]
            changed = [k for k in a.keys()|b.keys()
                       if k not in ("train_s","evaluation_s") and (k not in a or k not in b or a[k]!=b[k])]
            insist(not changed,"policy drift",TASKS[i],key,changed)
        models += len(initial)
        points += len(policy)
        print(f"PASS {TASKS[i]} {len(initial)} initializations, {len(policy)} checkpoints")
    end = next(entries)
    insist(first["event"]==end["event"]=="machine" and next(entries,None) is None,"file boundaries")
    insist(all(first[k]==end[k] for k in ("commit","binary","sources","cpu","system")),"changed build")
    insist(poses==4 and models==len(TASKS)*N and points==models*len(POINTS),"coverage")
    print(f"PASS all {models:,} release models and {points:,} checkpoint comparisons, {poses} cached tasks")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file",type=Path)
    cli.add_argument("--run",action="store_true",help="Collect a fresh set of population launches")
    cli.add_argument("--reference",type=Path,default=B/"raw/replication")
    args = cli.parse_args()
    if args.run:
        collect(args.file)
    audit(args.file,args.reference)

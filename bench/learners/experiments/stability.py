"""Collect the post-selection controls and consecutive population series."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from campaign import TASKS, metadata, emit, output, read, run
from meter import PowerLog
from quality import POINTS
from release import design, schedule
from scaling import fingerprint, process
from validate import insist

KINDS = ("paths","profile","endurance")
SOURCE = "5a425a85d7fc1ea99054944d52c8fa1fc0e762a74da7c7495c977ec5fee30f80"


def workload():
    tasks = list(range(len(TASKS)))
    yield "paths",1
    for task in tasks:
        yield "profile",task
    random.Random(11_087_701).shuffle(tasks)
    for task in tasks:
        yield "endurance",task


def snapshot():
    raw = subprocess.check_output(["vm_stat"],text=True)
    values = {k:int(v.strip().rstrip(".")) for k,v in
              (s.split(":") for s in raw.splitlines() if s.startswith(("Swapins:","Swapouts:","Pages throttled:")))}
    insist(len(values)==3,"VM counters unavailable")
    level = int(subprocess.check_output(["sysctl","-n","kern.memorystatus_vm_pressure_level"]))
    return dict(values,pressure=level,time=time.clock_gettime_ns(time.CLOCK_MONOTONIC))


def collect(folder,power):
    folder.mkdir(parents=True)
    for study in KINDS:
        (folder/study).mkdir()
    with output(folder/"host.jsonl") as log:
        for study,t in workload():
            file = folder/study/(TASKS[t]+".jsonl.gz")
            with output(file) as f:
                host = metadata()
                emit(f,host)
                insist(host["sources"]==SOURCE,"unexpected engine inputs")
                emit(f,design(study,t))
                with PowerLog(f,power):
                    for label,spec,args in schedule(study,t):
                        before = snapshot()
                        emit(log,dict(position="before",name=label,**before))
                        insist(0<before["pressure"]<4,"critical pressure",label)
                        r = run(f,label,args,extra=dict(spec=spec),dual_clock=study!="profile")
                        after = snapshot()
                        emit(log,dict(position="after",name=label,**after))
                        insist(r["ok"] and r["rows"][-1]["peak_footprint"]<8_000_000_000 and
                               0<after["pressure"]<4,"command, memory or pressure failure",label)
                emit(f,metadata())


def compare(a,b):
    expected = iter(read(a))
    observed = iter(read(b))
    paired = 0
    for u,v in zip(expected,observed,strict=True):
        insist(u["event"]==v["event"],"layout")
        if u["event"]!="run":
            continue
        insist(u["cmd"]==v["cmd"] and u["ok"] and v["ok"],"command",v["label"])
        for kind in ("initial","policy"):
            x,y = [[p for p in r["rows"] if p["type"]==kind] for r in (u,v)]
            insist(len(x)==len(y)>0,"count",kind)
            for p,q in zip(x,y):
                insist(fingerprint(p)==fingerprint(q),"drift",kind,v["label"],q["learner"])
            if kind=="policy":
                paired += len(x)
    return paired


def audit(folder,reference):
    files = [folder/study/(TASKS[t]+".jsonl.gz") for study,t in workload()]
    insist(set(folder.rglob("*.jsonl.gz"))==set(files),"unexpected archives")
    logs = iter(read(folder/"host.jsonl"))
    out = []
    old = set()
    keys = set()
    last = 0
    for f in files:
        study = f.parent.name
        r = process(f)
        insist(r["source"]==SOURCE,"engine digest",f)
        before = reference/study/f.name
        if study!="endurance" and before.exists():
            r["matches"] = compare(before,f)
            old.add(before)
        for x in r["rows"]:
            a,b = next(logs),next(logs)
            insist(a["name"]==b["name"]==x["label"] and a["position"]=="before"
                   and b["position"]=="after","host window")
            insist(last<=a["time"]<=x["launch_ns"]<x["exit_ns"]<=b["time"],"clocks")
            last = b["time"]
            insist(all(0<u["pressure"]<4 for u in (a,b)) and x["footprint"]<8e9,"memory")
            x["hosts"] = [a,b]
            if study=="endurance":
                cohort = range(x["first_seed"],x["first_seed"]+x["count"])
                insist(x["count"]==512 and x["training_decisions"]==512_000_000 and
                       keys.isdisjoint(cohort),"learner count or reuse")
                keys.update(cohort)
        out.append(r)
    insist(next(logs,None) is None,"extra measurements")
    insist(old==set((reference/"paths").glob("*.jsonl.gz"))|set((reference/"profile").glob("*.jsonl.gz"))
           and len(old)==9,"missing comparison")
    insist(len(keys)==350*512 and len({r["binary"] for r in out})==1,"incomplete series")
    pairs = sum(r.get("matches",0) for r in out)
    insist(pairs==512*(len(POINTS)*21+14),"cross-version comparison")
    return dict(series=out,seeds=len(keys),matches=pairs)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="mode",required=True)
    acquire = commands.add_parser("collect")
    acquire.add_argument("folder",type=Path)
    acquire.add_argument("--power",action="store_true")
    analyze = commands.add_parser("audit")
    analyze.add_argument("folder",type=Path)
    analyze.add_argument("--reference",type=Path,required=True,help="Earlier control runs with paths/ and profile/")
    analyze.add_argument("--json",type=Path,required=True)
    args = p.parse_args()
    if args.mode=="collect":
        collect(args.folder,args.power)
    else:
        data = audit(args.folder,args.reference)
        with args.json.open("x") as f:
            json.dump(data,f,sort_keys=True,indent=1,allow_nan=False)
            f.write("\n")
        print("PASS",data["seeds"],"endurance policies,",data["matches"],"cross-version checkpoint pairs")

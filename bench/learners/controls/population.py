"""One predeclared, alternating series of matched full-board jobs on Apple M4."""
import argparse
import ctypes as C
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import numpy as np

CWD = Path(__file__).resolve().parent
BASE = CWD.parent
sys.path.insert(0,str(BASE/"navix_compare"))

from bridge import Engine, NAMES, PIN, E, EPISODES, digest
from launch import ROOT, TASKS, PowerLog, emit, insist, metadata, ns, output, provenance, sha, trial

BUDGETS = (100_000,1_000_000)
LIMIT = 7200
FILES = ("LOGS.md","POPULATION_PLAN.md","xla_memory.py","check_logs.py","packed.py","population.py")


def schedule(pilot=False):
    blocks = list(itertools.product(NAMES,(8000,) if pilot else BUDGETS))
    random.Random(850103).shuffle(blocks)
    for j,(task,budget) in enumerate(blocks):
        n = 16 if pilot else 512
        seed = (8_400_001 if pilot else 8_500_001)+10_000*task
        for engine in (("matched","metal") if j%2 else ("metal","matched")):
            yield dict(task=task,budget=budget,engine=engine,learners=n,seed=seed,
                       block=0,warm=False,objects=True,packed=engine=="matched",
                       label=f"{TASKS[task]}-{budget}-0-{engine}")


def qualification(where):
    plans = [json.loads((where/(k+".json")).read_text()) for k in ("ordinary","compact")]
    for expected,r in enumerate(plans):
        insist(r["navix"]==PIN and r["packed"]==bool(expected) and r["backend"]=="cpu","wrong memory probe")
        insist(r["task"]==5 and r["learners"]==512 and r["decisions_each"]==1_000_000,"memory shape")
    insist(plans[0]["compiler_bytes"]>4_000_000_000>=plans[1]["compiler_bytes"]>0,"invalid buffer plan")
    cases = list(itertools.product((16,512),NAMES))
    tape = where/"qualification.jsonl"
    for (n,i),line in zip(cases,tape.read_text().splitlines(),strict=True):
        row = json.loads(line)
        spec = dict(task=i,n=n,seed=8_300_001+10_000*i+1000*(n>16),budget=32_000 if n==16 else 8_000)
        insist(row["spec"]==spec and row["pin"]==PIN and not row.get("error"),"unqualified log mode")
        a,b = row["ordinary"],row["packed"]
        insist(not a["packed"] and b["packed"],"wrong mode")
        insist(a["summary"]["steps"]==n*spec["budget"] and a["state"] and a["payload"],"empty outputs")
        for k in ("summary","state","payload"):
            insist(a[k]==b[k],"output mismatch",k)
    return {f.name:sha(f) for f in (tape,where/"ordinary.json",where/"compact.json")}


def controls(task,seed,n):
    engine = Engine(task,True)
    seeds = np.arange(seed,seed+n,dtype=np.uint32)
    w = engine.weights(seeds)
    insist(len(set(map(digest,w)))==n,"duplicate initial models")
    data = dict(seeds=seeds,sha256=np.array(digest(w)))
    for name,weights in (("uniform",np.zeros_like(w)),("initial",w)):
        result = engine.games(seeds,weights)
        insist(result["reward"].shape==(n,EPISODES) and EPISODES==100,"control evaluation")
        data.update({name+"_"+k:v for k,v in result.items()})
    return data


def pressure():
    if sys.platform!="darwin":
        raise RuntimeError("Use the M4 collection protocol on macOS")
    level = C.c_int()
    size = C.c_size_t(C.sizeof(level))
    if C.CDLL(None).sysctlbyname(b"kern.memorystatus_vm_pressure_level",
                                  C.byref(level),C.byref(size),None,0):
        raise RuntimeError("Cannot read system memory pressure")
    return level.value


def vm():
    out = subprocess.check_output(["vm_stat"],text=True)
    swap = {k:int(v.strip().rstrip(".")) for k,v in (l.split(":") for l in out.splitlines()
            if l.startswith(("Swapins:","Swapouts:")))}
    return dict(time=ns(),pressure=pressure(),**swap)


class Guard:
    """Sample pressure within the child on a bounded communicate wait."""
    def __init__(self):
        self.samples = []

    def __call__(self,argv,*,cwd,capture_output,text,timeout):
        insist(capture_output and text,"expected diagnostic pipes")
        start = time.monotonic()
        with subprocess.Popen(argv,cwd=cwd,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as child:
            try:
                while True:
                    level = pressure()
                    self.samples.append([ns(),level])
                    if level>=4:
                        raise RuntimeError("Critical memory pressure")
                    remaining = timeout-(time.monotonic()-start)
                    if remaining<=0:
                        raise subprocess.TimeoutExpired(argv,timeout)
                    try:
                        stdout,stderr = child.communicate(timeout=min(remaining,5.))
                        return subprocess.CompletedProcess(argv,child.returncode,stdout,stderr)
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException as exc:
                child.kill()
                stdout,stderr = child.communicate()
                if isinstance(exc,subprocess.TimeoutExpired):
                    exc.stdout = stdout.encode()
                    exc.stderr = stderr.encode()
                raise


def run(args):
    jobs = list(schedule(args.pilot))
    initials = [(f"initial-{t}.npz",next(j for j in jobs if j["task"]==t)) for t in NAMES]
    collect(args,jobs,initials,FILES)


def collect(args,jobs,initials,files):
    """Execute each scheduled process once. Reference policies can span several seed blocks."""
    q = qualification(args.qualification)
    manifest = dict(pilot=args.pilot,schedule=jobs,timeout=LIMIT,power=args.power,
                    qualification=q,**provenance(True))
    manifest["files"].update({str((CWD/k).relative_to(ROOT)):sha(CWD/k) for k in files})
    insist(manifest["platforms"]=="cpu","requires JAX_PLATFORMS=cpu")
    print("Pressure at start",pressure(),flush=True)
    dest = args.dest
    dest.mkdir(parents=True)
    with (dest/"plan.json").open("x") as f:
        print(json.dumps(manifest,indent=2,sort_keys=True),file=f)
    for name,job in initials:
        initial = controls(job["task"],job["seed"],job["learners"])
        with (dest/name).open("xb") as out:
            np.savez_compressed(out,**initial)
    for i,job in enumerate(jobs):
        guard = Guard()
        name = job["label"]
        with output(dest/(name+".jsonl.gz")) as f:
            with PowerLog(f,args.power):
                begin = vm()
                insist(begin["pressure"]<4,"severe pressure before launch")
                r = trial(job,dest,LIMIT,runner=guard)
                r["vm"] = dict(before=begin,samples=guard.samples,after=vm())
                try:
                    insist(r["ok"],"failed child",r.get("failure"))
                    d = r["data"]
                    if job["engine"]=="metal":
                        s = next(x for x in r["rows"] if x["type"]=="summary")
                        peak = max(d["peak_rss"],s["peak_footprint"],s["peak_metal"])
                    else:
                        peak = max(d["peak_rss"],d["export_peak_rss"])
                    insist(0<peak<8_000_000_000,"memory ceiling",peak)
                    insist(r["vm"]["after"]["pressure"]<4,"critical pressure")
                except Exception:
                    r.update(ok=False,guard_error=traceback.format_exc().replace(str(Path.home()),"~"))
                emit(f,r)
        if not r["ok"]:
            print(r.get("guard_error",r.get("failure",""))[-1500:],flush=True)
            print(r.get("stderr","")[-800:],flush=True)
            raise RuntimeError(f"Stopped on retained failure {name}")
        print(i+1,len(jobs),name,f'{d["steps"]} decisions in {d["train_s"]:.5f}s, '
              f'{r["success"]:.3%} wins, {peak/1e6:.1f} MB peak',flush=True)
    post = metadata()
    with (dest/"end.json").open("x") as f:
        print(json.dumps(post,indent=2,sort_keys=True),file=f)
    insist(all(post[k]==manifest["host"][k] for k in ("sources","binary")),"training code changed")
    insist(all(sha(ROOT/name)==value for name,value in manifest["files"].items()),"benchmark changed")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path)
    cli.add_argument("--qualification",type=Path,default=BASE/"raw/matched-memory")
    cli.add_argument("--power",action="store_true")
    cli.add_argument("--pilot",action="store_true",help="16 learners at 8,000 decisions on separate seeds")
    run(cli.parse_args())

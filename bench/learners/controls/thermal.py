"""Full 1M-slot initial and ten repeated calls per backend for the sustained control."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"navix_compare"))
sys.path.insert(0,str(HERE.parent))
from campaign import ROOT, TASKS, PRIMARY, metadata, emit, read, output, run
from meter import PowerLog, integrate
from validate import insist, io_check
from bridge import PIN, metal_options

BUDGET, N, REPEATS = 1_000_000,16,10
ENGINES = ("metal","matched","stock")


def order():
    tasks = list(PRIMARY)
    random.Random(612708).shuffle(tasks)
    # Run each engine twice in each position in its task block.
    for j,task in enumerate(tasks):
        for i in range(3):
            yield task,ENGINES[(i+j)%3]


def ns():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


def base(task):
    return 6_500_001+10_000*task


def sha(obj):
    return hashlib.sha256(json.dumps(obj,allow_nan=False,sort_keys=True).encode()).hexdigest()


def cpu_series(task,mode):
    """Executed in a fresh child. JIT once, synchronize every invocation."""
    begin = ns()
    import resource
    import worker
    from agents import check_pin,key_set,matched,stock
    import jax
    insist(check_pin()==PIN,"wrong pin")
    seeds = list(range(base(task),base(task)+N))
    keys = key_set(seeds)
    agent = stock(task,BUDGET) if mode=="stock" else matched(task,seeds,keys,BUDGET)
    jax.block_until_ready(keys)
    setup = ns()
    executable = jax.jit(jax.vmap(agent.train)).lower(keys).compile()
    ready = ns()
    args = SimpleNamespace(task=task,seed=base(task),mode=mode,budget=BUDGET,learners=N,objects=False)
    config = dict(event="compile",pin=PIN,backend=jax.default_backend(),jax=jax.__version__,
                  devices=list(map(str,jax.devices())),begin_ns=begin,setup_ns=setup,ready_ns=ready)
    emit(sys.stdout,config)
    for rep in range(REPEATS+1):
        start = ns()
        state,logs = jax.block_until_ready(executable(keys))
        finish = ns()
        payload,stats = worker.extract(agent,args,state,logs)
        # Hash diagnostics, terminal masks, every model and per-update counts.
        fingerprint = {k:worker.digest(v) for k,v in payload.items()}
        if rep==0:
            anchor = sha([stats,fingerprint])
        insist(sha([stats,fingerprint])==anchor,"JAX replay",mode,task,rep)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        emit(sys.stdout,dict(event="run",rep=rep,ok=True,from_ns=start,done_ns=finish,peak_rss=rss,
                             record=stats,digests=fingerprint,signature=anchor))
        del state,logs,payload


def series(dest,task,mode,use_power):
    with output(dest) as f:
        emit(f,dict(event="design",host=metadata(),task=task,mode=mode,first_seed=base(task),
                    learners=N,budget=BUDGET,repeats=REPEATS))
        ok = True
        with PowerLog(f,use_power):
            if mode=="metal":
                flags = metal_options(task,range(base(task),base(task)+N),BUDGET)
                for i in range(REPEATS+1):
                    r = run(f,f"{TASKS[task]}-{mode}-{i}",flags,extra={"rep":i},dual_clock=True)
                    ok &= r["ok"]
            else:
                cmd = [sys.executable,str(Path(__file__).relative_to(ROOT)),"child",str(task),mode]
                emit(f,dict(event="command",cmd=["python",*cmd[1:]],launch_ns=ns()))
                try:
                    p = subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True,timeout=3600)
                    end = ns()
                    for line in p.stdout.splitlines():
                        emit(f,json.loads(line))
                    emit(f,dict(event="status",rc=p.returncode,exit_ns=end,
                                stderr=p.stderr.replace(str(Path.home()),"~")))
                    ok = p.returncode==0
                except Exception:
                    emit(f,dict(event="failure",detail=traceback.format_exc().replace(str(Path.home()),"~")))
                    ok = False
        emit(f,metadata())
    return ok


def read_series(file,task,mode):
    it = iter(read(file))
    design = next(it)
    insist((design["first_seed"],design["task"],design["mode"])==(base(task),task,mode),"trial")
    insist((design["learners"],design["budget"],design["repeats"])==(N,BUDGET,REPEATS),"plan")
    data = []
    prior = 0
    if mode!="metal":
        cmd,comp = next(it),next(it)
        insist(cmd["cmd"]==["python",str(Path(__file__).relative_to(ROOT)),"child",str(task),mode],
               "worker command")
        insist(comp["pin"]==PIN and comp["backend"]=="cpu","pin, platform")
        prior = comp["ready_ns"]
        insist(cmd["launch_ns"]<comp["begin_ns"]<comp["setup_ns"]<prior,"JAX setup")
        compile_s = (prior-comp["setup_ns"])*1.e-9
        through_ready = (prior-cmd["launch_ns"])*1.e-9
    for i in range(REPEATS+1):
        r = next(it)
        insist(r["ok"] and r["rep"]==i,"repeat")
        if mode=="metal":
            expected = metal_options(task,range(base(task),base(task)+N),BUDGET)
            insist(r["cmd"]==["./metalpuffer",*map(str,expected),"--jsonl","-"],"Metal command")
            g = io_check(r,dual_clock=True)
            w,s,ready = [g[k][0] for k in ("interval","summary","ready")]
            if not i:
                compile_s = ready["compile_s"]
                through_ready = (w["from_ns"]-r["launch_ns"])*1.e-9
            start,stop = w["from_ns"],w["done_ns"]
            elapsed = s["train_s"]
            insist(r["uptime_launch_ns"]<=w["uptime_from_ns"]<w["uptime_done_ns"]
                   <=r["uptime_exit_ns"],"raw uptime bracket")
            raw = (w["uptime_done_ns"]-w["uptime_from_ns"])*1.e-9
            insist(math.isclose(elapsed,raw,abs_tol=.001),"clock")
            signature = sha([{k:v for k,v in x.items() if k not in ("train_s","evaluation_s")}
                             for x in g["initial"]+g["policy"]])
            insist(len(g["initial"])==len(g["policy"])==N and
                   [v["seed"] for v in g["policy"]]==list(range(base(task),base(task)+N)),"models")
            insist(len({v["weight_digest"] for v in g["policy"]})==N,"duplicate weights")
            count = s["training_decisions"]
            updates = s["optimizer_updates"]
            rss = s["peak_rss"]
        else:
            start,stop = r["from_ns"],r["done_ns"]
            elapsed = (stop-start)*1.e-9
            signature = sha([r["record"],r["digests"]])
            insist(signature==r["signature"],"JAX signature")
            count = r["record"]["steps"]
            updates = r["record"]["optimizer_updates"]
            rss = r["peak_rss"]
            insist(sum(r["record"]["decisions"])==count,"JAX counts")
        if not i:
            original = signature
        if mode=="stock":
            slots = (BUDGET//2048)*2048
            insist(N*slots-sum(r["record"]["reset_slots"])==count and
                   updates==N*(BUDGET//2048)*8,"deferred count")
        else:
            insist(count==N*BUDGET and updates==N*BUDGET//400,"controlled count")
        insist(prior<=start<stop and signature==original,"replay",i)
        prior = stop
        data.append(dict(start=start,stop=stop,train_s=elapsed,sps=count/elapsed,
                         decisions=count,updates=updates,rss=rss))
    if mode!="metal":
        info = next(it)
        insist(info["rc"]==0 and info["exit_ns"]>stop,"worker")
    power,end = next(it),next(it)
    insist(power["event"]=="power" and next(it,None) is None,"evidence")
    for k in ("sources","binary","cpu","compiler","system"):
        insist(design["host"][k]==end[k],"changed build",k)
    return data,compile_s,through_ready,power["rows"]


def render(folder):
    from statistics import median
    from tables import LABELS,table,row,num,fmt
    lines = ["# Sustained software controls","",
             "Each task and backend used eleven full training passes on the M4. "
             "Each pass started from scratch with the same fixed 16 keys and 16 environments "
             "per learner. There is one initial training call followed by ten measured "
             "repetitions. These are correlated timing trials with no additional learning "
             "evidence. The [plan](PLAN.md) defines the scope and the "
             "[original comparison](../navix_compare/RESULTS.md) gives the learning results.","",
             "Metal runs in a fresh process every time. Matched NAVIX uses a CPU callback for "
             "the common game. Stock NAVIX uses other game rules and a different model. "
             "Both JAX series compile once, then invoke the same compiled function repeatedly. "
             "The first training pass excludes compilation on all backends. The ready time "
             "includes process launch, imports, preparation and compilation. JAX training "
             "also includes creation of model parameters and initial states. Each timing "
             "waits for device completion. All training records were compared against the "
             "first call, including model digests and decision counts.","",
             "The nominal budget is 1M per learner. The stock series includes only full "
             "rollouts and the rates exclude deferred reset slots. The table shows actual "
             "decisions per pass. Times are in seconds. Drift compares the last five with the "
             "previous five via medians. Elapsed time spans the first through last training "
             "calls, including validation gaps. Thermal state is the worst sampled code in that "
             "interval. PSTR power averages use only the ten repeated training windows. "
             "Thermal stabilization cannot be inferred solely from these samples.",""]
    lines += table("Task|Backend|Decisions|Compile|Ready|First train|Next 10 median|Worst|M/s|Drift|Elapsed|Thermal|W")
    for t in PRIMARY:
        for mode in ENGINES:
            stem = TASKS[t]+"-"+mode+".jsonl.gz"
            data,compile_s,ready,samples = read_series(folder/stem,t,mode)
            first = data[0]
            times = [x["train_s"] for x in data[1:]]
            rates = [x["sps"] for x in data[1:]]
            drift = median(rates[-5:])/median(rates[:5])-1
            start,end = first["start"],data[-1]["stop"]
            flags = [r[2] for r in samples if start<=r[0]<=end]
            sensor = integrate(samples,[(r["start"],r["stop"]) for r in data[1:]]) if samples else {}
            lines.append(row(LABELS[t],f"[{mode}](../raw/sustained-navix/{stem})",
                             fmt(first["decisions"]),num(compile_s,3),num(ready,3),num(first["train_s"],3),
                             num(median(times),3),num(max(times),3),num(median(rates)/1e6,3),
                             f"{100*drift:+.2f}%",num((end-start)/1e9,1),max(flags,default="—"),
                             num(sensor.get("avg_W") if sensor else None,2)))
    lines += ["","In the [isolated NAVIX environment](../navix_compare/README.md#reproduction), "
              "run the suite from the repository root. Leave out the run command to audit the "
              "checked-in data.","","```bash","D=$(mktemp -d)","B=bench/learners",
              'python3 "$B/controls/thermal.py" run "$D/raw" --power',
              'python3 "$B/controls/thermal.py" check "$D/raw" "$D/SUSTAINED.md"',"```","",
              "To audit the saved trials, use `bench/learners/raw/sustained-navix` "
              "as the input to `check`."]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="action",required=True)
    child = sub.add_parser("child")
    child.add_argument("task",type=int,choices=PRIMARY)
    child.add_argument("engine",choices=("stock","matched"))
    execute = sub.add_parser("run")
    execute.add_argument("dest",type=Path)
    execute.add_argument("--power",action="store_true")
    execute.add_argument("--tasks",type=int,nargs="+",default=PRIMARY,choices=PRIMARY)
    execute.add_argument("--engines",nargs="+",default=ENGINES,choices=ENGINES)
    check = sub.add_parser("check")
    check.add_argument("source",type=Path)
    check.add_argument("report",type=Path)
    opts = cli.parse_args()
    if opts.action=="child":
        cpu_series(opts.task,opts.engine)
    elif opts.action=="check":
        text = render(opts.source)
        with opts.report.open("x") as f:
            f.write(text)
    else:
        opts.dest.mkdir(parents=True)
        failures = []
        for t,kind in order():
            if t not in opts.tasks or kind not in opts.engines:
                continue
            file = opts.dest/(TASKS[t]+"-"+kind+".jsonl.gz")
            try:
                insist(series(file,t,kind,opts.power),"training failure",file.name)
                records,_,_,_ = read_series(file,t,kind)
                print(file.name,records[-1]["train_s"],"s",flush=True)
            except Exception:
                err = traceback.format_exc().replace(str(Path.home()),"~")
                with file.with_suffix(".error.txt").open("x") as stream:
                    stream.write(err)
                print(err,flush=True)
                failures.append(file.name)
        if failures:
            sys.exit(f"Failed series retained {failures}")

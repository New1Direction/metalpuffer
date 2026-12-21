"""Helpers for running native cohorts. All timings come from synchronized work."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT/"metalpuffer"
TASKS = ("empty-5x5","empty-8x8","empty-16x16","doorkey-8x8","fourrooms",
         "keycorridor","simplecrossing","lavagap","dynamicobstacles","multiroom",
         "memory","unlock","fetch","putnear","redbluedoors","obstructedmaze")
PRIMARY = (1,3,4,5,8,6)


def emit(f, row):
    print(json.dumps(row,sort_keys=True,separators=(",",":"),allow_nan=False),file=f,flush=True)


def info(command):
    return subprocess.run(command.split(),cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,timeout=15).stdout.strip()


def metadata():
    source = hashlib.sha256()
    paths = [ROOT/"Makefile",ROOT/"src/main.mm",ROOT/"src/protein_selection.hpp",ROOT/"src/protein.mm"]
    for sub in ("src/learners","shaders/learners","envs/minigrid"):
        paths.extend(p for p in sorted((ROOT/sub).glob("*")) if p.suffix in (".h",".hpp",".metal",".mm"))
    for p in paths:
        source.update(str(p.relative_to(ROOT)).encode())
        source.update(p.read_bytes())
    return dict(event="machine", time=time.time(), commit=info("git rev-parse HEAD"),
                system=info("sw_vers"), cpu=info("sysctl -n machdep.cpu.brand_string"),
                ram=info("sysctl -n hw.memsize"), thermal=info("pmset -g therm"),
                power=info("pmset -g batt"), swap=info("sysctl vm.swapusage"),
                compiler=info("clang++ --version"), binary=hashlib.sha256(BINARY.read_bytes()).hexdigest(),
                sources=source.hexdigest())


def output(filename):
    return (gzip.open if str(filename).endswith(".gz") else open)(filename,"xt")


def read(filename):
    with (gzip.open if str(filename).endswith(".gz") else open)(filename,"rt") as f:
        yield from map(json.loads,f)


def run(f, label, flags, timeout=900, extra=None, *, dual_clock=False):
    cmd = ["./metalpuffer", *map(str,flags),"--jsonl","-"]
    record = dict(event="run",label=label,cmd=cmd,time=time.time(),ok=False)
    if extra:
        record.update(extra)
    try:
        if dual_clock:
            # Retain the native interval and PSTR clock. Also bracket the
            # process on the unadjusted clock used for training durations.
            record["uptime_clock"] = time.get_clock_info("perf_counter").implementation
            record["uptime_launch_ns"] = time.perf_counter_ns()
        record["launch_ns"] = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        proc = subprocess.run(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                              text=True,timeout=timeout)
        record["exit_ns"] = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        if dual_clock:
            record["uptime_exit_ns"] = time.perf_counter_ns()
        record["process_s"] = (record["exit_ns"]-record["launch_ns"])*1e-9
        record["rc"] = proc.returncode
        if proc.stderr:
            record["stderr"] = proc.stderr
        records = [json.loads(row) for row in proc.stdout.splitlines()]
        record["rows"] = records
        record["ok"] = bool(proc.returncode == 0 and records and
                            records[-1]["type"] == "summary" and records[-1]["faults"] == 0)
    except subprocess.TimeoutExpired as e:
        record["failure"] = "timeout"
        record["timeout_s"] = timeout
        record["partial"] = (e.stdout or b"").decode(errors="replace")
    except Exception as e:
        record["failure"] = repr(e)
    emit(f,record)
    if not record["ok"]:
        print(label,"FAILED",record.get("stderr",record.get("failure")),flush=True)
    else:
        data = records[-1]
        print(label, f'{data["train_s"]:.4f}s  {data["sps"]*1e-6:.3f}M/s  '
                     f'success={data["success"]:.4f}  reward={data["mean_return"]:.5f}',flush=True)
    return record


def settings(task, seed, learners, steps=1_000_000):
    flags = ["--env","minigrid-"+TASKS[task],"--learners",learners,"--seed",seed,
             "--envs-per-learner",16,"--steps-per-learner",steps,"--hidden",64,
             "--fp16","--horizon",64,"--epochs",2,"--minibatches",1,
             "--eval-episodes",100,"--encoder","relative"]
    if task == 10:
        flags += ["--arch","mingru","--layers",1,"--obs","first-person"]
    else:
        flags += ["--arch","mlp","--layers",2,"--obs","full"]
    return flags


def baseline(f):
    ok = True
    for ordinal in range(3):
        for task in range(16):
            seed = 215_000+task*100+ordinal
            flags = settings(task,seed,1)
            for kind, suffix in (("uniform",["--mode","eval","--random-policy"]),
                                 ("standalone",["--eval-at","100000,1000000"])):
                outcome = run(f,f"{kind}-{TASKS[task]}-{seed}",flags+suffix,timeout=180)
                ok &= outcome["ok"]
    return ok


if __name__ == "__main__":
    import sys
    with output(sys.argv[1]) as f:
        emit(f,metadata())
        ok = baseline(f)
        emit(f,metadata())
    sys.exit(0 if ok else 1)

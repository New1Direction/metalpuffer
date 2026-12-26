"""Compare both complete scaling passes. Detect the original clock failure."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median

from campaign import TASKS, PRIMARY, read
from quality import HERE
from release import design, schedule
from scaling import fingerprint
from tables import LABELS, table, row, num
from validate import io_check, insist

FIRST_ERROR = "scale-dynamicobstacles-train-release-128-2"


def sweep(task, original):
    file = TASKS[task]+".jsonl.gz"
    location = HERE/"raw"/("clock-control" if original else "release/scale")/file
    records = iter(read(location))
    host = next(records)
    plan = design("scale",task)
    if original:
        del plan["dual_clock"]
    insist(next(records)==plan,"design")
    failed = []
    data = {}
    for name,spec,args in schedule("scale",task):
        rec = next(records)
        insist(rec["label"]==name and rec["spec"]==spec and name not in data,"case order",name)
        insist(rec["cmd"]==["./metalpuffer",*map(str,args),"--jsonl","-"],name)
        try:
            io_check(rec,dual_clock=not original)
        except ValueError as ex:
            if not original or ex.args!=(("time accounting",FIRST_ERROR),):
                raise
            failed.append(name)
        insist(rec["rc"]==0 and rec["ok"],"engine failure",name)
        s = rec["rows"][-1]
        insist(s["samples"]==spec["count"]*1_000_000 and not s["faults"],"budget",name)
        last = rec["launch_ns"]
        summary = []
        elapsed = 0
        for point in rec["rows"]:
            if point["type"]=="policy":
                summary.append(fingerprint(point))
            if point["type"]=="interval":
                for k in ["from_ns","done_ns","evaluated_ns","reported_ns"]:
                    insist(last<=point[k]<=rec["exit_ns"],"invalid monotonic timestamp",name)
                    last = point[k]
                elapsed += point["done_ns"]-point["from_ns"]
        count = 7*spec["count"] if spec["mode"]=="train" else 0
        insist(len(summary)==count, "policy count",name)
        data[name] = dict(spec=spec,sps=s["sps"],n=count,
                          fp=hashlib.sha256(b"".join(summary)).hexdigest(),
                          outer_minus_inner_us=(rec["process_s"]-s["wall_s"])*1.e6,
                          train_delta_us=(elapsed*1.e-9-s["train_s"])*1.e6)
        if not original:
            uptime = (rec["uptime_exit_ns"]-rec["uptime_launch_ns"])*1.e-9
            data[name].update(same_clock_us=(uptime-s["wall_s"])*1.e6,
                              outer_delta_us=(rec["process_s"]-uptime)*1.e6)
    sensor,end = next(records),next(records)
    insist(sensor["event"]=="power" and next(records,None) is None and
           host["binary"]==end["binary"] and host["sources"]==end["sources"],"evidence boundaries",task)
    return data,failed,(host["binary"],host["sources"])


def compare():
    n = jobs = 0
    errors = []
    detail = []
    minimum = []
    timer = []
    miss = []
    sps = defaultdict(list)
    for t in PRIMARY:
        old,failed,host = sweep(t,True)
        new,_,other = sweep(t,False)
        errors.extend(failed)
        insist(host==other and set(old)==set(new),"unequal experiments")
        for k in old:
            a,b = old[k],new[k]
            insist((a["spec"],a["fp"],a["n"])==(b["spec"],b["fp"],b["n"]),"learner drift",k)
            n += a["n"]
            jobs += 1
            minimum.append(b["same_clock_us"])
            timer.append(b["outer_delta_us"])
            if b["outer_minus_inner_us"]<0:
                miss.append(k)
            if a["spec"]["count"]==512 and a["spec"]["mode"]=="train":
                sps[t].append((a["sps"]*1e-6,b["sps"]*1e-6))
            if k==FIRST_ERROR:
                detail.append(a)
    insist(jobs==594 and n==6*3*7*2047 and errors==[FIRST_ERROR],"extent",jobs,n,errors)
    lines = ["# Scaling clock audit","",
             f"The [first sweep](raw/clock-control) failed one timing assertion in {jobs} processes. "
             f"The recorded wall time for `{FIRST_ERROR}` exceeded the parent measurement by "
             f"{-detail[0]['outer_minus_inner_us']:.3f} µs. The process completed normally. "
             f"Its seven training windows summed to {-detail[0]['train_delta_us']/1000:.3f} ms "
             "less on CLOCK_MONOTONIC than the recorded training duration on steady_clock.","",
             "The [instrumentation amendment](PERFORMANCE_PLAN.md) preserved all clocks and added "
             "an independent outer bracket. The [second full pass](raw/release/scale) used "
             "the same executable, flags, order and seeds. Every native steady-clock duration "
             f"fit its corresponding bracket, with at least {min(minimum)/1000:.3f} ms to spare. "
             "Every monotonic timestamp was in order. The difference between the two outer "
             f"durations ranged from {min(timer)/1000:.3f} to {max(timer)/1000:.3f} ms. "
             f"The first pass’s mixed-clock assertion would fail on {len(miss)} second-pass "
             f"runs. All {n:,} cross-pass policy rows matched apart from clock fields. "
             "A repeated seed contributes no additional independent learning evidence.","",
             "## Training throughput at 512 policies","",
             "Each entry is the median of three full PPO runs in millions of decisions per "
             "second. Both columns use the same steady-clock training interval. The first "
             "sweep stays separate from [the release results](PERFORMANCE.md).",""]
    lines += table("Task|First sweep|Second sweep|Change")
    for i in PRIMARY:
        left,right = map(median,zip(*sps[i]))
        lines.append(row(LABELS[i],num(left),num(right),f"{100*(right/left-1):+.2f}%"))
    lines += ["","Run `python3 bench/learners/clock_audit.py` to check the complete evidence. "
              "For the original strict assertion, use the auditor at commit `0f84047` "
              "on the files in `raw/clock-control`."]
    if miss:
        lines += ["","The second pass had the following cross-clock inversions.",""]
        lines.extend("- `"+v+"`" for v in miss)
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output",type=Path)
    opts = p.parse_args()
    text = compare()
    if opts.output:
        with opts.output.open("x") as f:
            f.write(text)
    else:
        print(text,end="")

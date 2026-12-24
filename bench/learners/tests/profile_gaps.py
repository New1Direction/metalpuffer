"""Exercise the Duel profiler with controlled CPU split delays, saving every sample."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import re
from statistics import median, mean
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE.parent))
import test_instrumentation as spec

CASES = {"gpu": {"MP_CPU_SHARE":"0"}, "auto": {},
         "wait": {"MP_CPU_SHARE":"0.5", "MP_CPU_THREADS":"1"}}
ARGS = spec.SELF_PLAY+["--num-envs", "8192", "--total-steps", str(20 * 8192 * 16)]


def trial(name, trace):
    options = {"MP_PROFILE_KERNELS":"1","MP_CPU_SHARE_DEBUG":"1",**CASES[name]}
    if trace:
        options["MP_PROFILE_INTERVALS"] = "1"
    out, records = spec.run(ARGS, options)
    return dict(case=name, options=options, steps=records[-1]["steps"], iterations=len(records),
                lines=[s for s in out.splitlines() if s.startswith(("[profile]", "[cpu-share]"))])


def read(file):
    with file.open() as f:
        header = json.loads(next(f))
        rows = list(map(json.loads, f))
    assert header["args"] == ARGS and header["timeout_s"] == 300
    assert [r["case"] for r in rows] == [name for i in range(12) for name in CASES]
    return rows


def collect(file, trace):
    with file.open("x") as f:
        meta = dict(args=ARGS, timeout_s=300, sha256=hashlib.sha256(spec.BIN.read_bytes()).hexdigest())
        print(json.dumps(meta),file=f,flush=True)
        for i in range(12):
            for name in CASES:
                print(json.dumps(trial(name, trace)),file=f,flush=True)


SPANS = re.compile(r"\[profile\] elapsed spans ([\d.]+) ms/iter \| between buffers ([\d.]+) ms/iter \| span coverage ([\d.]+)%")
REQUIRED = {"rollout_net", "rollout_opp", "env_step", "flash_ppo", "adamw"}


def gap(line):
    # Use the start and finish of every buffer to partition the clock window
    # into segments, then count those that have no executing command buffer.
    iteration, span, width, *edges = map(float, line.split()[2:])
    assert all(math.isfinite(x) for x in (iteration, span, width, *edges))
    assert len(edges)==10 and 0 < width <= span and max(edges)==0
    intervals = list(zip(edges[::2], edges[1::2], strict=True))
    assert all(a<=b for a,b in intervals)
    cuts = sorted({-width,0,*(x for x in edges if -width < x < 0)})
    idle = sum(b-a for a,b in zip(cuts,cuts[1:])
               if not any(start<=a and b<=finish for start,finish in intervals))
    return iteration,span,idle


def check(rows, fixed):
    test = spec.KernelProfileTests()
    for name in CASES:
        samples = [r for r in rows if r["case"]==name]
        summary, spans, idle, original, count = [], [], [], [], 0
        for r in samples:
            assert r["steps"] == 2_621_440 and r["iterations"] == 20
            expected = {"MP_PROFILE_KERNELS":"1", "MP_CPU_SHARE_DEBUG":"1", **CASES[name]}
            if fixed:
                expected.update(MP_PROFILE_INTERVALS="1")
            assert r["options"] == expected
            text = "\n".join(r["lines"])
            assert "[profile] dropped:" not in text and "invalid command windows" not in text
            assert "over 17 iterations (61 encoders/iter" in text
            ms, active, coverage = map(float,spec.PROFILE_SUM.search(text).groups())
            assert min(ms,active)>0 and abs(ms/active*100-coverage)<0.2
            summary.append((ms,active,coverage))
            if fixed:
                test.assert_profile(text, REQUIRED)
                span, wait, pct = map(float,SPANS.search(text).groups())
                assert abs(span-wait-active)<0.00051 and abs(ms/span*100-pct)<0.06
                vals = [gap(s) for s in r["lines"] if s.startswith("[profile] window ")]
                if name=="gpu":
                    assert not vals and wait==0.0
                else:
                    assert [v[0] for v in vals] == list(range(3,20))
                    assert abs(mean(v[1] for v in vals)-span)<0.000001
                    assert abs(mean(v[2] for v in vals)-wait)<0.000001
                    count += len(vals)
                spans.append(span)
                idle.append(wait)
                original.append(pct)
            elif name=="wait":
                assert coverage<80, "historical CPU delay was lost"
        print(name, "median kernel ms, GPU ms, coverage",*(f"{median(x):.4f}" for x in zip(*summary)),
              "failures",sum(v[2]<80 for v in summary),"of",len(samples))
        if fixed:
            print("   span ms, gap ms, elapsed coverage",*(f"{median(x):.4f}" for x in (spans,idle,original)),
                  "verified windows",count)
    if fixed:
        print("PASS all three CPU split controls and 408 physical timing windows")


def repetitions(file, fixed):
    key = "test_self_play_profile_times_the_opponent_separately"
    with file.open() as f:
        head = json.loads(next(f))
        rows = list(map(json.loads,f))
    assert head["timeout_s"] == 300 and head["spec"] == key and head["n"] == len(rows) == 32
    test = spec.KernelProfileTests()
    for i, r in enumerate(rows):
        assert r["index"] == i and r["args"] == ARGS and r["pass"]
        assert [item["iter"] for item in r["iteration_metrics"]] == list(range(1,21))
        text = "\n".join(r["profile"])
        test.assert_profile(text,REQUIRED)
        assert bool(SPANS.search(text)) == fixed
        assert tuple(map(float,spec.PROFILE_SUM.search(text).groups())) == (
            r["sum_ms"],r["command_ms"],r["coverage_pct"])
    rates = [r["coverage_pct"] for r in rows]
    print("Unmodified test, 32 repetitions, min/median/max", min(rates),median(rates),max(rates))
    return head["binary"]


def archive(folder):
    failure = (folder/"failure.log").read_text()
    assert "test_self_play_profile_times_the_opponent_separately" in failure
    assert "AssertionError: 51.9 not greater than or equal to 80.0" in failure
    for controlled, repeated, fixed in (("before", "repetitions", False), ("after", "corrected", True)):
        binary = repetitions(folder/(repeated+".jsonl"),fixed)
        series = folder/(controlled+".jsonl")
        with series.open() as f:
            assert json.loads(next(f))["sha256"] == binary
        check(read(series),fixed)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--run",action="store_true")
    p.add_argument("--archive",action="store_true",help="Check the complete directory of published controls")
    p.add_argument("--before",action="store_true",help="Read or reproduce the original profiler failure")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    if args.archive:
        if args.run or args.before:
            p.error("--archive takes only the record directory")
        archive(args.file)
    else:
        if args.run:
            collect(args.file, not args.before)
        check(read(args.file), not args.before)

"""Cross-check both complete JAX/Metal passes, including the failed time diagnostic."""
import argparse
import json
from pathlib import Path

import numpy as np
from campaign import read
from tables import table,row
from validate import insist

BASE = Path(__file__).resolve().parent/"raw"


def compare(before,after):
    left = BASE/"navix-clock-control"
    right = BASE/"navix-study"
    for a in (before,after):
        insist(a["suite"]=="study" and a["replayed"] and not a["partial"] and len(a["records"])==60,
               "requires both complete replay audits")
    labels = [x["label"] for x in before["records"]]
    insist(labels==[x["label"] for x in after["records"]],"schedule")
    insist(before["timing_failures"] and not after["timing_failures"],"timing status")
    same = [0,0,0,0,0]
    changed = []
    failed = []
    for label,old,new in zip(labels,before["records"],after["records"],strict=True):
        f = label+".jsonl.gz"
        x,_ = read(left/f)
        y,_ = read(right/f)
        insist(x["cmd"]==y["cmd"] and x["job"]==y["job"] and x["ok"] and y["ok"],label)
        kind = x["job"]["engine"]
        n = x["job"]["learners"]
        if kind=="metal":
            insist(old["uptime_train_s"] is None and new["uptime_train_s"]>0,"dual timestamps")
        if not old["clock_ok"]:
            outer = (x["uptime_exit_ns"]-x["uptime_launch_ns"])*1e-9
            difference = 1000.*(x["process_s"]-outer)
            failed.append((label,old["clock_error_ms"],difference,new["clock_error_ms"]))
        with np.load(left/(label+".npz"),allow_pickle=False) as a, \
                np.load(right/(label+".npz"),allow_pickle=False) as b:
            insist(set(a.files)==set(b.files),"archive fields",label)
            for key in a.files:
                u,v = a[key],b[key]
                if u.dtype!=v.dtype or u.shape!=v.shape or u.tobytes()!=v.tobytes():
                    changed.append((label,key))
            if kind!="metal":
                same[0] += int(np.array_equal(a["done_bits"],b["done_bits"]))
                same[1] += int(x["data"]["parameter_sha256"]==y["data"]["parameter_sha256"])
            if kind!="stock":
                same[2] += int((a["weights"].view(np.uint32)==b["weights"].view(np.uint32)).all(axis=1).sum())
                agree = ((a["reward"].view(np.uint32)==b["reward"].view(np.uint32)) &
                         (a["steps"]==b["steps"]) & (a["flags"]==b["flags"]))
                same[3] += int(agree.sum())
                same[4] += n
    clocks = [abs(x["clock_error_ms"]) for x in after["records"]]
    lines = ["# NAVIX replication and clocks","",
             "The [first control](../raw/navix-clock-control) paired a steady-clock "
             "training duration with the difference between two CLOCK_MONOTONIC timestamps "
             "for validation. Its analyzer rejected two records. Both failures remain "
             "reproducible. The measured outer difference subtracts the process uptime "
             "duration from the process monotonic duration. All times below are milliseconds.",""]
    lines += table("Launch|First training difference|First outer difference|New training difference")
    for label,a,b,c in failed:
        lines.append(row(f"`{label}`",f"{a:+.5f}",f"{b:+.5f}",f"{c:+.5f}"))
    lines += ["","The [second control](../raw/navix-study) uses new uptime endpoints around "
              "the original Metal training interval and checks the same 1 ms bound. "
              f"The largest absolute difference was {max(clocks):.6f} ms. All 60 commands "
              "were repeated, in the same order. Both experiments replayed every evaluation "
              "from the exported parameters. Repeated seeds count once.","",
              f"Across passes, {same[0]}/36 JAX terminal masks and {same[1]}/36 final JAX "
              f"parameter digest lists agreed. {same[2]}/{same[4]} matched-workload policies "
              f"had identical exported FP32 weights and {same[3]:,}/76,800 CPU episodes "
              "agreed on reward bits, termination flags and duration.",""]
    if changed:
        lines += ["The following archive fields changed between runs.",""]
        lines.extend(f"- `{label}` · `{key}`" for label,key in changed)
    else:
        lines += ["Every array in every corresponding archive was byte-identical."]
    lines += ["","Recompute after [building the bridge](README.md#reproduction). "
              "The first audit must write its report and exit with the original failed labels. "
              "The second must pass.","",
              "```bash","D=$(mktemp -d)","B=bench/learners","A=$B/navix_compare",
              'if python3 "$A/analyze.py" "$B/raw/navix-clock-control" --replay --json "$D/first.json"',
              "then exit 1","fi",
              'python3 "$A/analyze.py" "$B/raw/navix-study" --replay --json "$D/second.json"',
              'python3 "$B/navix_clocks.py" "$D/first.json" "$D/second.json" "$D/CLOCKS.md"',"```"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("first",type=Path)
    p.add_argument("second",type=Path)
    p.add_argument("out",type=Path)
    opts = p.parse_args()
    content = compare(json.loads(opts.first.read_text()),json.loads(opts.second.read_text()))
    with opts.out.open("x") as f:
        f.write(content)

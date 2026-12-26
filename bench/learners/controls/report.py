"""Render the locked full-board comparison, including each starting policy."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from campaign import PRIMARY, TASKS
from navix_report import diagnostics, lesson, timing, BUDGETS, RAW
from quality import GATES
from tables import row, table, pct, num, LABELS
from validate import insist


def thresholds(pairs,folder):
    def mark(rate,gate):
        return "yes" if rate>=gate else "no"
    lines = ["## Before any training","",
             "Each initialization was scored on the same unseen games as the corresponding "
             "trained exports. The last three columns compare mean success with the "
             "task target, grouped by budget. These are descriptive thresholds. They "
             "do not test non-inferiority. Count wins as strictly positive game rewards. "
             "Dynamic Obstacles can give a negative reward on collision.",""]
    lines += table("Task|Goal|Initial return|Initial wins|Reached at init|100K Metal / JAX|1M Metal / JAX")
    for t in PRIMARY:
        with np.load(folder/f"{t}.npz",allow_pickle=False) as f:
            r = f["reward"].astype(np.float64)
            insist(r.shape==(32,100) and np.isfinite(r).all(),"initial games")
        cells = []
        start = float((r>0).mean())
        for b in BUDGETS:
            win = pairs[t,b]["success"]
            cells.append(" / ".join(mark(win[k]["mean"],GATES[t]) for k in ("metal","matched")))
        lines.append(row(LABELS[t],pct(GATES[t]),num(r.mean(),4),pct(start),mark(start,GATES[t]),*cells))
    return lines


def render(data,initial,fixture):
    insist(data["suite"]=="objects" and data["replayed"] and not data["partial"],"full replay required")
    insist(not data["timing_failures"],"failed timing diagnostics")
    rows = {r["label"]:r for r in data["records"]}
    pairs = {(p["task"],p["budget"]):p for p in data["paired"]}
    insist(len(rows)==len(data["records"])==48 and len(pairs)==len(data["paired"])==12,"design")
    def lookup(t,b,mode):
        group = [rows[f"{TASKS[t]}-{b}-{block}-{mode}"] for block in (0,1)]
        insist(all(r["platform"]==("Metal" if mode=="metal" else "cpu") for r in group),"backend")
        return group
    delta = 1000*max(abs(r["clock_error_ms"]) for r in rows.values())

    lines = ["# Two PPO implementations using a full-board policy","",
             "[Predeclared control](PLAN.md) · [Reproduction](README.md) · "
             "[Initial models](../raw/objects-initial) · [Pilots](../raw/objects-pilot) · "
             "[Training records, models and scores](../raw/objects-study) · "
             "[Diagnostic tape](../raw/navix-diagnostics/objects.jsonl)","",
             "The [partial-view study](../navix_compare/RESULTS.md) found poor learning on "
             "several tasks. In this separate experiment both algorithms use a 32-unit tanh "
             "MLP with 176 inputs, full-board object features, an item estimate and the "
             "same task-dependent settings. DoorKey and KeyCorridor start with four "
             "interaction features connected to trainable weights. This can create a strong "
             "policy before the first update. The experiments change several choices "
             "together and use different seeds. They cannot isolate the effect of any one "
             "choice.","",
             "Both programs run on the same base M4. MetalPuffer runs training and worlds on "
             "the GPU. Pinned NAVIX runs on the CPU with JAX and a host callback to the same "
             "Farama-compatible games. Stock NAVIX and the published A100 results measure "
             "other workloads. No accelerator comparison follows from this experiment. "
             f"All 48 clocks passed the 1 ms check. The largest discrepancy was {delta:.3f} µs.",""]
    lines += thresholds(pairs,initial)+[""]+lesson(pairs,lookup)+timing(lookup)
    lines += diagnostics(fixture)
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audit",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--initial",type=Path,default=RAW/"objects-initial")
    parser.add_argument("--fixture",type=Path,default=RAW/"navix-diagnostics/objects.jsonl")
    args = parser.parse_args()
    result = render(json.loads(args.audit.read_text()),args.initial,args.fixture)
    with args.dest.open("x") as f:
        f.write(result)

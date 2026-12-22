"""Format a full audited scaling sweep, including 2,048 separate policies."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from campaign import PRIMARY,TASKS
from quality import POINTS
from release import counts, PASSES
from tables import LABELS,fmt,pct,num,row,table
from validate import insist


def record(samples,mode="train",n=512,variant="release"):
    [r] = [r for r in samples["summary"]
           if (r["mode"],r["count"],r["variant"])==(mode,n,variant)]
    return r


def report(items):
    studies = {x["task"]:x for x in items}
    insist(len(items)==len(PRIMARY) and set(studies)==set(PRIMARY),"tasks")
    sizes = counts("capacity")
    expected = 3*PASSES*len(sizes)
    prior = 0
    for t in PRIMARY:
        rec = studies[t]
        insist(rec["study"]=="capacity" and len(rec["rows"])==expected and
               rec["overlaps"]==PASSES*len(POINTS)*sum(sizes[:-1]),"incomplete",t)
        for r in rec["rows"]:
            insist(prior<r["launch_ns"]<r["exit_ns"],"overlap")
            insist(r["footprint"]<8e9,"memory")
            prior = r["exit_ns"]
    insist(len({x["binary"] for x in items})==len({x["source"] for x in items})==1,"mixed versions")
    processes = len(items)*expected
    repeated = sum(r["overlaps"] for r in items)
    peak = max(r["footprint"] for x in items for r in x["rows"])
    lines = ["# One to 2,048 independent policies on a base Apple M4","",
             "[Run schedule](../release.py) · [Raw records](../raw/capacity) · "
             "[Paired learning study](../QUALITY.md) · [Measured sources](SOURCES.md)","",
             f"Of {processes:,} launches, {processes//3:,} trained PPO, {processes//3:,} measured "
             f"environment stepping and {processes//3:,} measured inference. Each training "
             "launch used 16 environments and one million decisions per policy. "
             "At 2,048 learners that means 32,768 worlds and "
             "2.048 billion actual training decisions, with a separate model and optimizer "
             "for every learner. Every larger training run included all the seeds used at "
             f"the smaller counts within each repeat. All {repeated:,} overlapping "
             "checkpoint records matched after excluding the two timing fields. "
             f"The highest physical footprint across all runs was {peak/1e9:.3f} GB.","",
             "The task, model, memory features and PPO settings come from the "
             "[native recipes](../configs/confirm.json). One process trains all "
             "learners using shared Metal dispatches. These are capacity tests with "
             "new seeds. The standalone comparison uses 512 learners. The "
             "[published NAVIX work](https://arxiv.org/abs/2407.19396) used different "
             "workloads and hardware. It supplies no matching A100 measurement for "
             "this table.","",
             "![Throughput and memory over twelve population sizes](../charts/capacity.svg)","",
             "## Training throughput","",
             "Median of three independent processes, in millions of decisions per "
             "second. Commands are synchronized. Setup, seven separate evaluations "
             "and output are excluded from training time. Caches were uncontrolled. "
             "Per-task links give every raw launch in order.",""]
    links = [f"[{LABELS[t]}](../raw/capacity/{TASKS[t]}.jsonl.gz)" for t in PRIMARY]
    lines += table("Learners|Worlds|"+"|".join(links))
    for n in sizes:
        lines.append(row(fmt(n),fmt(n*16),*[num(record(studies[t],n=n)["sps"]/1e6) for t in PRIMARY]))
    for n in (512,1024,2048):
        lines += ["",f"## {n:,} learners","",
                  "Times are medians in seconds. Verified includes launch, compilation, "
                  "setup, training and all seven evaluations through the last reported "
                  "score. Exit includes teardown. Updates are summed independent optimizer "
                  "steps for one run. The final column counts policies that reached the "
                  "task win-rate threshold in their 100 final games, also a median.",""]
        lines += table("Task|Updates|Train|Verified|Exit|M/s range|Per learner/s|Policies/min|Return|Success|Meet gate")
        for t in PRIMARY:
            x = record(studies[t],n=n)
            rr = [r for r in studies[t]["rows"] if r["mode"]=="train" and r["count"]==n]
            insist(len(rr)==3 and all(r["training_decisions"]==n*1_000_000 for r in rr),"count")
            updates, = {r["optimizer_updates"] for r in rr}
            lines.append(row(LABELS[t],fmt(updates),num(x["train_s"],3),
                             num(x["launch_to_verified_s"],3),num(x["process_s"],3),
                             f'{x["min_sps"]/1e6:.2f}–{x["max_sps"]/1e6:.2f}',
                             num(x["per_learner_sps"],0),num(x["policies_per_min"],0),
                             num(x["mean_return"],4),pct(x["success"]),fmt(x["solved"])))
        lines += ["","The first two rate columns are separate microbenchmarks. The "
                  "environment rate uses random actions. The inference rate uses fixed "
                  "inputs from a seeded reset, including initial item estimates where "
                  "applicable. Compilation and ready times cover fresh processes on a used "
                  "system. Peak physical memory is the largest over three training "
                  "runs. System sensor estimates use PSTR. Energy per million uses "
                  "training windows, while energy per successful policy charges for "
                  "the whole process. A dash means incomplete sensor coverage.",""]
        lines += table("Task|Game M/s|Inference M/s|Compile ms|Ready ms|Peak MB|MB per learner|J/M|J per success")
        for t in PRIMARY:
            d = studies[t]
            x = record(d,n=n)
            lines.append(row(LABELS[t],num(record(d,"env",n)["sps"]/1e6),
                             num(record(d,"inference",n)["sps"]/1e6),
                             num(x["compile_s"]*1e3),num(x["ready_s"]*1e3),
                             num(x["peak"]/1e6,1),num(x["peak"]/n/1e6,3),
                             num(x.get("J_per_M"),3),num(x.get("J_per_solved"),3)))
    lines += ["","## First and later processes at 2,048","",
              "The first launch does not imply an empty shader cache. These are end-to-end "
              "seconds for the first process and the median of the next two at that "
              "size. System swap snapshots bound the entire task sweep, including the "
              "other sizes and applications. They cannot identify an individual process "
              "as a source of paging.",""]
    lines += table("Task|First exit s|Later exit s|Median planned MB|Peak Metal MB|Peak RSS MB|Swap used before → after")
    def used(x):
        return x.split("used = ")[1].split()[0] if "used = " in x else "—"
    for t in PRIMARY:
        d = studies[t]
        x = record(d,n=2048)
        planned = median(r["planned_bytes"] for r in d["rows"] if r["mode"]=="train" and r["count"]==2048)
        lines.append(row(LABELS[t],num(x["first_process_s"],3),num(x["later_process_s"],3),
                         num(planned/1e6,1),num(x["peak_metal"]/1e6,1),num(x["peak_rss"]/1e6,1),
                         " → ".join(map(used,d["swap"]))))
    lines += ["","## Reproduction","",
              f'Engine source digest `{items[0]["source"]}`, executable SHA-256 `{items[0]["binary"]}`. '
              "The [replication source tree](SOURCES.md) matches the measured engine inputs.","",
              "### Check the archived runs","",
              "From the repository root, use Python 3.13 to verify the six archives and "
              "rebuild the report. Only the final chart command needs NumPy and Matplotlib.","",
              "```bash","set -e","B=bench/learners","OUT=$(mktemp -d)",
              'python3 "$B/scaling.py" "$B"/raw/capacity/*.jsonl.gz --json "$OUT/capacity.json"',
              'python3 "$B/experiments/capacity.py" "$OUT/capacity.json" "$OUT/CAPACITY.md"',
              'cmp "$B/experiments/CAPACITY.md" "$OUT/CAPACITY.md"',
              'python3 "$B/figures.py" "$OUT/charts" --scaling "$OUT/capacity.json"',"```","",
              "### Collect a fresh set on Apple silicon","",
              "This runs all 648 trials with the current checkout. Each task uses three "
              "shuffled repeats and keeps the same starting seed across population sizes "
              "within a repeat. The collector stops on a failed launch or a physical "
              "footprint of 8 GB or more. For timing without power sampling, omit the "
              "sampler build and the `--power` flag.","",
              "```bash","set -e","B=bench/learners","OUT=$(mktemp -d)","make metalpuffer",
              "mkdir -p bench/head_to_head/build",
              "clang++ -O2 -std=c++20 -fobjc-arc bench/head_to_head/native/power.mm "
              "-framework Foundation -framework IOKit -o bench/head_to_head/build/power",
              'python3 "$B/release.py" capacity "$OUT/runs" --tasks 1 3 4 5 8 6 --power',
              'python3 "$B/scaling.py" "$OUT"/runs/*.jsonl.gz --json "$OUT/capacity.json"',
              'python3 "$B/experiments/capacity.py" "$OUT/capacity.json" "$OUT/CAPACITY.md"',"```"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("input",type=Path)
    cli.add_argument("report",type=Path)
    args = cli.parse_args()
    content = report(json.loads(args.input.read_text()))
    with args.report.open("x") as f:
        f.write(content)

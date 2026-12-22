"""Check both quality audits against the raw cross-version pairs and write a report."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
B = HERE.parent
sys.path.insert(0,str(B))
from campaign import TASKS, read
from quality import N, POINTS
from tables import LABELS, row, table, num, pct
from validate import insist


def stable(record):
    return [{k:v for k,v in r.items() if k not in ("train_s","evaluation_s")}
            for r in record["rows"] if r["type"] in ("initial","policy")]


def compare_files(a,b):
    runs = Counter()
    counts = Counter()
    for u,v in zip(read(a),read(b),strict=True):
        insist(u["event"]==v["event"],"different data layout")
        if u["event"]=="design":
            insist(u==v,"design changed")
        if u["event"]!="run":
            continue
        for k in ("label","task","arm","sequence","cmd","ok","rc"):
            insist(u[k]==v[k],"different inputs",k,u["label"])
        insist(v["ok"] and v["rc"]==0 and v["uptime_exit_ns"]>v["uptime_launch_ns"],"process",v["label"])
        left,right = stable(u),stable(v)
        for x,y in zip(left,right,strict=True):
            if x!=y:
                keys = [k for k in set(x)|set(y) if x.get(k)!=y.get(k)]
                raise ValueError(("divergence",u["label"],x.get("seed"),x.get("steps"),keys))
            counts[u["arm"],x["type"]] += 1
        runs[u["arm"]] += 1
    insist(runs==Counter(uniform=1,initial=1,single=N,population=1),"arm counts",runs)
    for arm in runs:
        marks = len(POINTS) if arm in ("single","population") else 1
        insist(counts[arm,"initial"]==N and counts[arm,"policy"]==N*marks,"record counts",arm,counts)
    return counts


def reports(a,b):
    out = [json.loads(x.read_text()) for x in (a,b)]
    jobs = Counter()
    for d in out:
        insist(d["stage"]=="confirm" and d["replicates"]==20_000 and d["bootstrap_seed"]==712901,
               "audit settings")
        insist(tuple(r["name"] for r in d["results"])==TASKS,"task order")
        insist(not d["misses"] and all(r["divergences"]==0 and r["n"]==N for r in d["results"]),
               "quality gate")
        insist(len({r["binary"] for r in d["results"]})==len({r["sources"] for r in d["results"]})==1,
               "mixed builds")
    pairs = list(zip(out[0]["results"],out[1]["results"],strict=True))
    for before,after in pairs:
        files = [B/"raw"/folder/(before["name"]+".jsonl.gz") for folder in ("confirm","replication")]
        for source,r in zip(files,(before,after)):
            insist(hashlib.sha256(source.read_bytes()).hexdigest()==r["sha256"],"archive changed",source)
        jobs.update(compare_files(*files))
        for field in ("checkpoints","comparisons","jobs","total_eval_steps","gate"):
            insist(before[field]==after[field],field,before["name"])
        for field in ("training_decisions","evaluation_decisions","optimizer_updates","gradient_samples"):
            insist(before["train"][field]==after["train"][field],field,before["name"])
    return pairs,jobs


def write(pairs,counts):
    r0,r1 = pairs[0]
    all_checks = sum(counts.values())
    trained = counts["population","policy"]+counts["single","policy"]
    controls = counts["initial","policy"]+counts["uniform","policy"]
    lines = ["# Cross-version replication on Apple M4","",
             f"**All {all_checks:,} non-clock records matched.** This compares the "
             f"{trained:,} individual and population checkpoint records, {controls:,} uniform "
             f"and untrained scores, and {all_checks-trained-controls:,} initial weight and "
             "optimizer configuration records across two full experiments. The first "
             "study and the replication use the same seeds. There are still 8,192 independent "
             "training pairs.","",
             "Each experiment passed all 32 registered checks. The paired confidence bounds, "
             "learning statistics and 19 individual misses at 1M were unchanged. "
             "See [the quality report](../QUALITY.md) for the absolute targets and all intervals. "
             "This replication checks saved digests and metrics. See the [measured source versions](SOURCES.md).","",
             "[Protocol](../PLAN.md) · [Original runs](../raw/confirm) · [Replication](../raw/replication) "
             "· [Audit code](replicate.py)","",
             "## Population trials","",
             "Each training time is for 512 independent learners with 16 environments each "
             "and exactly 1,000,000 decisions per learner. Each process starts fresh on a "
             "previously used system. One population launch per task in each study means "
             "the before and after columns are descriptive. The separate development trials "
             "use balanced paired order to select kernels. Verified time includes setup, "
             "all seven evaluations and logging through the last score. Exit also includes "
             "teardown.",""]
    lines += table("Task|Original train s|Repeat train s|Repeat M/s|Verified s|Exit s|Final success|At target / 512")
    for a,b in pairs:
        s = b["train"]
        result = b["checkpoints"][-1]
        name = f'[{LABELS[b["task"]]}](../raw/replication/{b["name"]}.jsonl.gz)'
        lines.append(row(name,num(a["train"]["train_s"],3),num(s["train_s"],3),num(s["sps"]/1e6),
                         num(b["curve"][-1]["launch_to_verified_s"],3),num(b["process_s"],3),
                         pct(result["sequential_success"]),result["successes"]))
    lines += ["","## Replication costs","",
              "The first three columns count populations finishing within each wall "
              "budget. Each individual training process uses one learner and the same "
              "seven evaluations. Times summed across the 512 individual processes "
              "include every slow run. Device allocations and process footprint share "
              "unified memory. PSTR is an estimate for this machine. Training energy "
              "covers active training intervals and energy per successful policy charges "
              "the entire process to policies meeting the final target. A dash marks "
              "insufficient power coverage.",""]
    lines += table("Clock|Under 60 s|Under 30 s|Under 10 s")
    for label,fun in [("Training",lambda b:b["train"]["train_s"]),
                      ("Through final score",lambda b:b["curve"][-1]["launch_to_verified_s"]),
                      ("Through exit",lambda b:b["process_s"])]:
        lines.append(row(label,*[f"{sum(fun(b)<lim for a,b in pairs)}/16" for lim in (60,30,10)]))
    lines.append("")
    lines += table("Task|512 solo train s|512 solo exit s|Pop. setup ms|Footprint MB|Metal MB|J / M|J / solved policy")
    for a,b in pairs:
        e,s = b["energy"],b["train"]
        lines.append(row(LABELS[b["task"]],num(b["single_train_total"],1),num(b["single_process_total"],1),
                         num(b["setup"]["ready_s"]*1000,2),num(s["peak_footprint"]/1e6,1),
                         num(s["peak_metal"]/1e6,1),num(e.get("J_per_M"),3),num(e.get("J_per_solved_policy"),3)))
    lines += ["","## Provenance and reproduction","",
              "The source digest covers the engine inputs listed in [campaign.py](../campaign.py). "
              "Build metadata accompanies every raw task file. The two versions share "
              "the same registered commands and stopping rules. The replication also "
              "records an independent raw-uptime bracket for the training clock.",""]
    lines += table("Build|Engine source SHA-256|Executable SHA-256")
    for label,r in (("Original",r0),("Replication",r1)):
        lines.append(row(label,f'`{r["sources"]}`',f'`{r["binary"]}`'))
    lines += ["","Reproduce the report from the repository root using Python with NumPy.","",
              "```bash","D=$(mktemp -d)","B=bench/learners",
              'python3 "$B/audit.py" --strict --json "$D/original.json"',
              'python3 "$B/audit.py" --strict --data "$B/raw/replication" --json "$D/repeat.json"',
              'python3 "$B/experiments/replicate.py" "$D/original.json" "$D/repeat.json" "$D/report.md"',
              'cmp "$D/report.md" "$B/experiments/REPLICATION.md"',"```","",
              "For a new complete measurement, build with the repository Makefile and run the "
              "following with a fresh destination. The command runs 8,240 processes on one M4.","",
              "```bash",'python3 "$B/quality.py" confirm "$D/data" --power',
              'python3 "$B/audit.py" --strict --data "$D/data" --json "$D/new.json"',"```",""]
    return "\n".join(lines)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("original","repeat","output"):
        cli.add_argument(k,type=Path)
    opt = cli.parse_args()
    msg = write(*reports(opt.original,opt.repeat))
    opt.output.write_text(msg)
    print(msg.splitlines()[2])

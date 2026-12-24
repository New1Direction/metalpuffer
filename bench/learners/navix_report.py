"""Render the two registered NAVIX controls from the independent replay audit."""
import argparse
from pathlib import Path
import json
from statistics import mean

from campaign import TASKS, PRIMARY, read
from tables import LABELS, ci, table, row, fmt, num, pct
from validate import insist

ROOT = Path(__file__).resolve().parent
RAW = ROOT/"raw"
GROUPS = {"metal":"Metal", "matched":"JAX + adapter"}
BUDGETS = (100_000,1_000_000)


def diagnostics(file=None):
    test = list(read(file or RAW/"navix-diagnostics/updates.jsonl"))
    metadata, results = test[0],test[1:]
    insist(sorted(x["task"] for x in results)==sorted(PRIMARY),"fixture list")
    insist(all(x["decisions"]==1600 and len(x["by_epoch"])==2 for x in results),"fixture size")
    lines = ["## Diagnostic batch","",
             "Before timing, the six task fixtures replayed 9,600 decisions using identical "
             "initial weights, inputs, recorded actions and old log probabilities. Observations, "
             "rewards, episode boundaries and shared-draw CDF choices agreed. The natural "
             f'rollouts included {sum(x["resets"] for x in results)} resets. The checks used '
             "a single unpermuted full minibatch to isolate the arithmetic. These diagnostics "
             "do not imply identical stochastic training trajectories.",""]
    if file is not None:
        insist(all(x["stored"]==5928 for x in results),"full-board shape")
    else:
        lines += ["The [first diagnostic](../raw/navix-diagnostics/first-check.log) failed on "
             "FourRooms at 5.2974 × 10⁻⁶ for the second value estimate. Our harness called "
             "plain Optax Adam. NAVIX uses injected hyperparameters, which affect rounding of "
             "the optimizer constants. Matching that call brought the second-epoch maximum "
             "there to 3.17 × 10⁻⁷. The action checker also now converts to NumPy before "
             "requesting float64. The [new checks](../raw/navix-diagnostics/updates.jsonl) "
             "capture both epochs separately. No tolerance changed.",""]
    lines += table("Max absolute error|First pass|Second pass|Limit")
    for field,limit in metadata["limits"].items():
        if field=="hidden":
            continue
        cells = []
        for epoch in (0,1):
            values = [x["by_epoch"][epoch].get(field) for x in results]
            if all(v is None for v in values):
                insist(field=="logp" and epoch==1,"missing test")
                cells.append("same behavior logp")
            else:
                insist(max(values)<=limit,field)
                cells.append(f"{max(values):.3g}")
        lines.append(row(field,*cells,f"{limit:.3g}"))
    return lines


def lesson(pairs,lookup):
    lines = ["## Common CPU evaluation","",
             "Both sides trained from the same initial parameters and the same game streams "
             "on each of 32 seeds. Two launches per task and budget each had 16 independent "
             "learners. Scores are means of 100 fresh games per policy. The audit re-evaluated "
             "all 768 exports and checked all 76,800 episode outcomes. The 100K and 1M budgets "
             "are separate training schedules. Deltas are Metal minus JAX with 95% intervals "
             "from 20,000 bootstrap samples of seed pairs. Each win-rate interval is in "
             "percentage points. Intervals are per task and budget.","",
             "Use these scores to assess the matched recipe only. The study did not pre-register "
             "a cross-framework non-inferiority claim. A wide interval or poor scores in both "
             "arms cannot show preserved quality.",""]
    for b in BUDGETS:
        lines += [f"### {b:,} training decisions per learner",""]
        lines += table("Task|Return Metal|Return JAX|Return Δ [95% CI]|Wins Metal|Wins JAX|Wins Δ pp [95% CI]|Meet gate Metal / JAX")
        for t in PRIMARY:
            group = pairs[t,b]
            insist(group["n"]==32,"pair count")
            ret,win = group["return"],group["success"]
            def delta(x,scale=1.,d=3):
                return num(x["delta"]*scale,d)+" "+ci(x["interval"],scale,d)
            solved = [sum(r["solved"] for r in lookup(t,b,k)) for k in GROUPS]
            lines.append(row(LABELS[t],num(ret["metal"]["mean"],4),num(ret["matched"]["mean"],4),
                             delta(ret),pct(win["metal"]["mean"]),pct(win["matched"]["mean"]),
                             delta(win,100,2),f"{solved[0]} / {solved[1]}"))
        lines.append("")
    return lines


def timing(lookup):
    lines = ["## Matched workloads on different backends","",
             "Each process has 256 concurrent environments. Rates divide total training "
             "decisions by the sum of two synchronized training intervals per cell. "
             "Times are means per process. M/s is millions of decisions per second. "
             "Updates sum independent optimizer steps in one invocation. Policies/minute "
             "measures completion of the specified budget on the training clock.","",
             "JAX train includes the initialization inside the compiled function. Metal "
             "train starts after setup. Launch through training end includes imports, "
             "compilation and initialization on both sides. Through score includes export, "
             "process exit and the common CPU evaluation. These wall times are for fresh "
             "processes on an already used system. Driver and OS caches were uncontrolled.",""]
    for b in BUDGETS:
        lines += [f"### {b:,} decisions per learner",""]
        lines += table("Task|Backend|Decisions|Updates|Train s|M/s|Per learner/s|Policies/min|Launch to train end s|CPU eval s|Through score s")
        for t in PRIMARY:
            for k,v in GROUPS.items():
                rows = lookup(t,b,k)
                a,c = rows
                insist(a["n"]==c["n"]==16 and a["envs"]==c["envs"]==256,"population")
                insist(a["decisions"]==c["decisions"]==16*b,"budget")
                insist(a["updates"]==c["updates"]==16*b//400,"updates")
                def avg(field):
                    return mean(x[field] for x in rows)
                rate = 16*b/avg("train_s")
                lines.append(row(LABELS[t],v,fmt(16*b),fmt(a["updates"]),num(avg("train_s"),3),
                                 num(rate/1e6,3),num(rate/16,0),num(60*rate/b,1),
                                 num(avg("launch_to_train_end_s"),3),num(avg("eval_s"),3),
                                 num(avg("through_score_s"),3)))
        lines += ["","Time to the task success gate uses the single final CPU check in each "
                  "block. A dash in either block indicates censoring at that budget. Peak "
                  "RSS is the larger host process counter, which does not capture the full "
                  "Metal unified-memory footprint. Do not compare these RSS values as GPU "
                  "memory. J per solved policy divides combined launch-through-score PSTR "
                  "energy by the total number reaching the individual gate. This includes "
                  "the cost of unsuccessful policies. If any sample interval lacks coverage "
                  "or no policy reaches the gate, this ratio is omitted.",""]
        lines += table("Task|Backend|Compile s|Exit s|RSS MB|RSS MB per policy|System J|J per solved|Goal|Verified s, blocks 1 / 2")
        for t in PRIMARY:
            for k,v in GROUPS.items():
                rows = lookup(t,b,k)
                reached = sum(x["solved"] for x in rows)
                rss = max(x["peak_rss"] for x in rows)/1e6
                both = all(x["process_energy"] for x in rows)
                energy = sum(x["process_energy"]["J"] for x in rows) if both else None
                lines.append(row(LABELS[t],v,num(mean(x["compile_s"] for x in rows),4),
                                 num(mean(x["launch_to_exit_s"] for x in rows),3),num(rss,1),num(rss/16,2),
                                 num(energy/2 if both else None,1),
                                 num(energy/reached if both and reached else None,2),pct(rows[0]["goal"]),
                                 " / ".join(num(x["target_s"],3) for x in rows)))
        lines.append("")
    return lines


def stock(lookup):
    lines = ["## Stock NAVIX on JAX CPU","",
             "This workload uses the upstream environments and default network. "
             "Each row is one launch with 16 independent learners and 256 environments. "
             "Slots are rounded down to full 128-tick rollouts. The terminal mask identifies "
             "deferred resets at which the sampled action is ignored. That slot is subtracted "
             "unless the terminal fell on the final tick, when no reset followed. The audit "
             "checks this count against the recorded step indices. The last column is a "
             "training statistic over completed episodes. The reward and observation contracts "
             "differ from the common CPU evaluation.",""]
    lines += table("Task|Nominal per learner|Slots|Deferred resets|Decisions|Updates|Compile s|Train s|M/s|Exit s|RSS MB|Training return")
    for b in BUDGETS:
        for t in PRIMARY:
            a, = lookup(t,b,"stock")
            lines.append(row(LABELS[t],fmt(b),fmt(a["slots"]),f'{a["slots"]-a["decisions"]:,}',
                             fmt(a["decisions"]),fmt(a["updates"]),num(a["compile_s"],3),
                             num(a["train_s"],3),num(a["sps"]/1e6,3),num(a["launch_to_exit_s"],3),
                             num(a["peak_rss"]/1e6,1),num(a["train_return"],4)))
    return lines


def pilots():
    lines = ["## Compiled JAX replay in the pilot","",
             "These [two-learner](../raw/nv-fixture) [pilots](../raw/nv-fixture2) used a nominal "
             "8K decisions per learner to test both training calls with the same keys. Times in "
             "seconds exclude compilation for the first and second calls. Full cold-process "
             "latency is reported separately. Identical replay checks cover parameter and "
             "done-mask hashes, episode counts, reward totals, update counts and decisions. "
             "This is a small replay check. It does not measure sustained throughput.",""]
    lines += table("Task|JAX workload|Train s|Compiled replay s|Exit incl. both s")
    for t in PRIMARY:
        for mode,label in (("matched","Adapter"),("stock","Stock")):
            file = RAW/("nv-fixture" if t==1 else "nv-fixture2")/(TASKS[t]+"-8000-0-"+mode+".jsonl.gz")
            r,_ = read(file)
            d = r["data"]
            insist(r["ok"] and d["warm_match"],"pilot")
            lines.append(row(LABELS[t],label,num(d["train_s"],4),num(d["warm_train_s"],4),num(r["process_s"],4)))
    return lines


def report(data):
    insist(data["suite"]=="study" and data["replayed"] and not data["partial"],"full replay required")
    insist(not data["timing_failures"],"failed timing diagnostics")
    rows = {r["label"]:r for r in data["records"]}
    pairs = {(p["task"],p["budget"]):p for p in data["paired"]}
    insist(len(rows)==len(data["records"])==60 and len(pairs)==len(data["paired"])==12,"design")
    def lookup(t,b,mode):
        group = [rows[f"{TASKS[t]}-{b}-{block}-{mode}"] for block in range(1 if mode=="stock" else 2)]
        insist(all(r["platform"]==("Metal" if mode=="metal" else "cpu") for r in group),"backend")
        return group

    lines = ["# NAVIX control experiments on one Apple M4","",
             "[Design](PLAN.md) · [Reproduction and environment differences](README.md) · "
             "[Raw records, models and episodes](../raw/navix-study) · "
             "[Original timing failures and replication](CLOCKS.md) · "
             "[Native population study](../QUALITY.md)","",
             "MetalPuffer ran on the M4 GPU. Pinned NAVIX ran on the M4 CPU using JAX. "
             "The common-environment adapter calls the native CPU reference at every tick. "
             "It tests equivalent work under a shared task definition and incurs a host "
             "callback. Stock NAVIX is compiled end to end with its own games. Those games "
             "are different. Neither result establishes an accelerator speed ratio or "
             "reproduces the [published A100 run](https://arxiv.org/abs/2407.19396).","",
             "The matched control uses a two-layer, 64-wide FP32 tanh MLP, partial symbolic "
             "inputs, 16 environments per learner, full 800-decision minibatches, two PPO "
             "epochs and Adam. Neither side uses the task-specific features, biases or "
             "interaction priors from the population study. Initial weights and episode keys "
             "match. Action RNG and floating-point reductions differ. See [the plan](PLAN.md) "
             "for the remaining differences.",""]
    lines += diagnostics()+[""]+lesson(pairs,lookup)+timing(lookup)+stock(lookup)+[""]+pilots()
    lines += ["","## Recompute the report","",
              "After [building the CPU bridge](README.md#reproduction), run these commands "
              "with NumPy installed. They replay the released archives without retraining.","",
              "```bash","D=$(mktemp -d)","B=bench/learners",
              'python3 "$B/navix_compare/analyze.py" "$B/raw/navix-study" --replay --json "$D/audit.json"',
              'python3 "$B/navix_report.py" "$D/audit.json" "$D/RESULTS.md"',"```"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    text = report(json.loads(args.evidence.read_text()))
    with args.output.open("x") as f:
        f.write(text)

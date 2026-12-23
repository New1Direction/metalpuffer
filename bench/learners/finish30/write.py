"""Generate the trial, quality, timing and energy tables from the full audit."""
from statistics import median

from tables import LABELS, ci, num, pct, row, table
from quality import GATES
from rounds import ARMS, CLOCKS, arms, group
from room import source_revision


def screen(data):
    source = source_revision(data["plan"]["revision"])
    bounds = data["plan"]["geometry"]
    lines = ["## MultiRoom kernel selection","",
             f"The [reference](https://github.com/New1Direction/metalpuffer/tree/{source}) "
             "uses the corrected observation cache. The development trials reuse the "
             "original development seeds. Each timing includes 131,072 decisions per "
             "policy. The isolated profiles use 8,192 and are excluded from timing "
             "selection. The launch counts are per candidate and each candidate "
             "shares the same control.","",
             f'Across {bounds["layouts"]:,} accepted choices of room parameters '
             f'and {bounds["positions"]:,} agent and goal combinations, the largest '
             f'coordinate separation was {bounds["max_axis_distance"]} cells. '
             "The tensor check compares the activations, gradients, actor weights, "
             "episode scores and training records for eight encoder, precision and "
             "architecture combinations, with 96 full checkpoints per variant.",""]
    lines += table("Learners|Variant|Control M/s|Variant M/s|Median gain|Faster|Drift cases|Tensors and snapshots|Rollout ms, control|Rollout ms, variant")
    for n,m in data["measurements"].items():
        for name,r in m.items():
            link = str(n)
            lines.append(row(link,name,num(r["baseline_mps"]),num(r["trial_mps"]),
                             f'{r["median_gain"]:+.2%}',r["faster"],len(r["differences"]),
                             "pass" if data["buffers"][name] else "miss",
                             num(r["baseline_gpu"]["rollout"]*1000),num(r["trial_gpu"]["rollout"]*1000)))
    choice = data["choice"]
    selection = (f"Selected `{choice}` for the separate paired runs." if choice!="ref" else
                 "No candidate qualified. MultiRoom has no additional timing pairs.")
    return lines+["",selection,""]


def report(data):
    blocks = data["blocks"]
    results = data["results"]
    summary = ["# Further measurements on the slower workloads","",
               "[Frozen design](PLAN.md) · [Reproduction](README.md) "
               "· [Original measurements](../experiments/SUSTAINED.md)","",
               "The starting point is the four tasks whose median process time exceeded "
               "30 s in the original sustained trials. On MultiRoom the question is whether "
               "the same training can run faster. On the other tasks, a new schedule "
               "spends fewer PPO passes later in training. Those are different workloads "
               "from the original. Timing includes all 512 million training decisions in "
               "every population, even if the learners miss their targets.",""]
    summary += table("Task|Candidate|Learning checks|Train <30|Verified <30|Exit <30|Median training rate gain|95% CI (%)")
    for t,v in results.items():
        candidate = {5:"3 → 2",9:data["screen"]["choice"],10:"4 → 3 → 2",15:"4 → 3 → 2"}[t]
        summary.append(row(LABELS[t],candidate,f'{sum(x["passes"] for x in v["checks"])}/4',
                           *["pass" if v["pass30"][k] else "miss" for k in CLOCKS],
                           f'{v["gain"]:+.2%}',ci(v["interval"],100,2)))
    n = len(blocks)
    count = sum(b["launches"] for b in blocks)
    pre = sum(b["comparisons"] for b in blocks)
    singles = sum(b["singles"] for b in blocks)
    summary += ["","A pass for a clock requires all ten candidate processes under "
                "30 s and all four quality comparisons for the task. Rate intervals "
                "resample ten paired processes 20,000 times. They describe this session "
                "on a used base M4. CPU launch, compilation and setup, seven synchronized "
                "evaluations of 100 games per learner, and output through the score are "
                "included in verified time. Exit also includes process completion.","",
                f'The audit checked {count:,} processes in {n} fresh paired groups. '
                f'All {pre:,} expected policy comparisons with the reference matched exactly, '
                f'as did {singles:,} checkpoint comparisons with individually launched '
                "candidate learners. Control and candidate output must agree in every "
                "non-clock field through decision 249,504 for schedules and through the "
                "final decision on MultiRoom.",""]
    if 9 in results:
        room = results[9]
        summary += [f'The MultiRoom candidate was faster in {room["faster"]}/10 full runs. '
                    f'The decision under the predeclared rule was **{"retain" if room["keep"] else "reject"}**.',
                    ""]
    summary += screen(data["screen"])
    summary += ["## Training and process timings","",
                "F is the original workload and C is the candidate. Durations are seconds. "
                "Training includes completed GPU work. Repeated runs use fresh processes "
                "on an already used system.",""]
    summary += table("Task|Arm|Clock|Median|Range|Under 60|Under 30|Under 10")
    for t,r in results.items():
        for a,clocks in r["clocks"].items():
            for code,v in clocks.items():
                summary.append(row(LABELS[t],"F" if a=="fixed" else "C",code,num(median(v),3),
                                   f"{min(v):.3f}–{max(v):.3f}",*[sum(x<limit for x in v) for limit in (60,30,10)]))
    summary += ["","## Paired quality","",
                "Both means must reach the task success gate and both returns must beat "
                "uniform. The pointwise 95% intervals resample whole seed pairs 20,000 "
                "times. The required lower bounds are −2 percentage points for success "
                "and 0.98 for relative return. Each comparison uses 5,120 pairs against "
                "the original policy training or 512 against separate candidate processes.",""]
    summary += table("Task|Decisions|Control|Win Δ (pp)|95% CI|Return ratio|95% CI|Absolute|Pass")
    for t,d in results.items():
        for q in d["checks"]:
            z = q["intervals"]
            summary.append(row(LABELS[t],f'{q["at"]:,}',q["reference"],num(q["difference"]*100,3),
                               ci(z["success_difference"],100),num(q["ratio"],4),ci(z["return_ratio"],1,4),
                               "yes" if q["absolute"] else "no","yes" if q["passes"] else "no"))
    summary += ["","## Final outcomes","",
                "Each arm includes all 5,120 final policies, even those with no wins. "
                "The bottom decile is ranked separately for each metric.",""]
    summary += table("Task|Arm|Target|Wins|Bottom wins|Misses|Zero wins|Mean return|Median|SD|Bottom return")
    for t,d in results.items():
        for a,m in d["scores"].items():
            w = m["wins"]
            summary.append(row(LABELS[t],"F" if a=="fixed" else "C",pct(GATES[t]),pct(w["mean"]),
                               pct(w["worst_decile"]),m["missed"],m["zero"],
                               *[num(m["returns"][k],4) for k in ("mean","median","sd","worst_decile")]))
    summary += ["","## Resources","",
                "Training rates are medians in millions of decisions per second. "
                "Memory is the largest physical footprint. Local PSTR estimates include "
                "all system activity. Energy per successful policy divides total energy "
                "through exit by the number of policies meeting the task target, "
                "including the energy of unsuccessful attempts in the numerator. "
                "A dash indicates missing coverage or no success.",""]
    summary += table("Task|Arm|Training M/s|Updates per launch|Gradient samples|Peak MB|Energy coverage|Median J/M|J per success|Peak thermal code")
    for t in results:
        for a in ARMS:
            ds = [b["values"][a] for b in blocks if b["task"]==t]
            s = [d["summary"] for d in ds]
            updates, = {v["optimizer_updates"] for v in s}
            samples, = {v["gradient_samples"] for v in s}
            active = [d["energy"]["active"]["J"]/512 for d in ds if d["energy"].get("active")]
            through = [d["energy"]["process"]["J"] for d in ds if d["energy"].get("process")]
            solved = sum(d["curve"][-1]["solved"] for d in ds)
            thermal = [d["energy"].get("worst_thermal") for d in ds]
            summary.append(row(LABELS[t],"F" if a=="fixed" else "C",num(median(v["sps"] for v in s)/1e6),
                               f"{updates:,}",f"{samples:,}",num(max(v["peak_footprint"] for v in s)/1e6,1),
                               f"{len(active)}/10 train, {len(through)}/10 exit",
                               num(median(active) if len(active)==10 else None,3),
                               num(sum(through)/solved if len(through)==10 and solved else None,3),
                               num(max(thermal) if None not in thermal else None,0)))
    summary += ["","## All pairs in launch order","",
                "The raw records are omitted. The 100K columns are identical "
                "in the two arms by design. Every mean contributes to the pooled analysis.",""]
    summary += table("Block|Task|First seed|First arm|F train|C train|F verified|C verified|F exit|C exit|100K wins|F 1M wins|C 1M wins")
    for b in blocks:
        t,j = b["task"],b["block"]
        f,c = [b["values"][a] for a in ARMS]
        label = LABELS[t]
        summary.append(row(j,label,group(t,j).start,"F" if arms(t,j)[0]=="fixed" else "C",
                           *[num(x[k],3) for k in CLOCKS for x in (f,c)],
                           pct(c["curve"][2]["wins"]["mean"]),
                           *[pct(x["curve"][-1]["wins"]["mean"]) for x in (f,c)]))
    return "\n".join(summary)+"\n"

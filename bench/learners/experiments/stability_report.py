"""Report on sustained runs and kernel costs after the implementation freeze."""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import mean,median

from stability import TASKS, SOURCE, insist, workload
from performance_report import record, stages
from tables import LABELS, num, pct, row, table


def link(r):
    t = r["task"]
    return LABELS[t]


def timings(rows,k):
    a = sorted(x[k] for x in rows)
    return median(a),a[ceil(.95*len(a))-1],a[-1]


def groups(data):
    items = data["series"]
    insist([(r["study"],r["task"]) for r in items]==list(workload()),"order")
    insist(all(r["source"]==SOURCE for r in items) and data["seeds"]==179_200 and data["matches"]==82_432,
           "population, build or comparison counts")
    paths = items[0]
    profiles = items[1:17]
    main = sorted(items[17:],key=lambda v:v["task"])
    insist(sum(len(v["rows"]) for v in profiles)==22 and sum(len(v["rows"]) for v in main)==350,
           "profiles or series")
    return paths,profiles,main


def report(data):
    paths,profiles,main = groups(data)
    all_runs = [v for r in main for v in r["rows"]]
    peak = max(x["footprint"] for x in all_runs)
    worst = max(all_runs,key=lambda x:x["process_s"])
    fastest = max(main,key=lambda r:record(r)["sps"])
    count = sum(x["process_s"]<60 for x in all_runs)
    text = ["# Consecutive 512-policy training runs on the M4","",
            f"**{count}/350** processes exited in under 60 seconds, including "
            "setup, PPO on 512 million training decisions, seven evaluations and "
            f"teardown. The longest took **{worst['process_s']:.3f} s** on "
            f"{LABELS[worst['task']]}. The highest per-task median was "
            f"**{record(fastest)['sps']/1e6:.2f} million training decisions/s** on "
            f"{LABELS[fastest['task']]}. The largest physical footprint across "
            f"these runs was **{peak/1e6:.1f} MB**.","",
            "[Protocol](STABILITY_PLAN.md) · "
            "[Independent training comparison](REPLICATION.md) · [Scaling](CAPACITY.md)","",
            "Every series used the [registered task-specific settings](../configs/confirm.json), "
            "16 environments per learner and one million actual training decisions per learner. "
            "Training used 512 distinct models and 8,192 concurrent games throughout. "
            "Each launch evaluated 100 held-out games per policy at each checkpoint. "
            "Across 179,200 new learner seeds this includes 17,920,000 final games. "
            "These are repeated timings and descriptive reliability measurements. "
            "Standalone pairing belongs to the separate quality study.","",
            "![Timing spread and training performance by task](../charts/stability.svg)","",
            "## Milestones across all 350 launches","",
            "The training clock includes all optimizer passes and waits for GPU completion. "
            "Through score starts just before launch. Through exit includes final output "
            "and teardown. The latter two clocks include all evaluations. These measurements "
            "are from fresh processes on a used system. Shader caches were uncontrolled.",""]
    text += table("Clock|Under 60 s|Under 30 s|Under 10 s")
    for name,k in (("Training","train_s"),("Through score","launch_to_verified_s"),("Through exit","process_s")):
        text.append(row(name,*[sum(x[k]<limit for x in all_runs) for limit in (60,30,10)]))
    text += ["","The rates below are training decisions per second, in millions. "
             "P95 is the nearest-rank 95th percentile. All times are seconds. "
             "Each task has 20 consecutive launches except Empty 8 with 50. "
             "The columns summarize the observed runs and do not assume independence "
             "of consecutive measurements.",""]
    text += table("Task|N|M/s|Median train|P95 train|Worst train|Median score time|Median exit|P95 exit|Worst exit")
    for r in main:
        x = record(r)
        text.append(row(link(r),x["n"],num(x["sps"]/1.e6),
                        *[num(t,3) for t in timings(r["rows"],"train_s")],
                        num(x["launch_to_verified_s"],3),
                        *[num(t,3) for t in timings(r["rows"],"process_s")]))
    text += ["","## Final evaluations","",
             "Win rates and returns average over all learners and games in each series. "
             "Min batch is the lowest final ensemble win rate for that task. The last "
             "two columns are counts of individual policies over the complete series. "
             "A task mean and an individual success threshold answer different questions.",""]
    text += table("Task|Policies|Return|Win rate|Min batch|At target|Zero wins")
    for r in main:
        arr = r["rows"]
        text.append(row(LABELS[r["task"]],f"{len(arr)*512:,}",num(mean(x["mean_return"] for x in arr),5),
                        pct(mean(x["success"] for x in arr)),pct(min(x["success"] for x in arr)),
                        f'{sum(x["solved"] for x in arr):,}',sum(x["zero"] for x in arr)))
    text += ["","## Thermal behavior and resource use","",
             "Conditioning is the time before the last ten launches. Rates are "
             "medians over the stated windows. Drift compares the last five rates "
             "to the preceding five by ratio of medians. The maximum thermal code "
             "refers to the sampled intervals in this series. These observations "
             "do not guarantee thermal equilibrium.",""]
    text += table("Task|Elapsed s|Conditioning s|First ten M/s|Last ten M/s|Drift|Thermal code|Peak MB|Swap-outs Δ|Pressure code")
    for r in main:
        x,arr = record(r),r["rows"]
        codes = [v["sensor"].get("worst_thermal") for v in arr]
        hosts = [sample for v in arr for sample in v["hosts"]]
        text.append(row(LABELS[r["task"]],num(x["elapsed_s"],1),num(x["conditioning_s"],1),
                        num(x["first10_sps"]/1.e6),num(x["last10_sps"]/1.e6),
                        f'{100*x["within_last10_delta"]:+.2f}%',max(codes) if None not in codes else "—",
                        num(x["peak"]/1.e6,1),hosts[-1]["Swapouts"]-hosts[0]["Swapouts"],
                        max(v["pressure"] for v in hosts)))
    text += ["","Peak MB is maximum reported physical footprint. The host counters "
             "measure the whole system. The swap-out delta spans each full series. Pressure "
             "code is the largest value sampled just before and after a process. Other "
             "applications can affect these measurements. Higher pressure between samples "
             "may go unseen.","",
             "PSTR is a local system sensor. J/M integrates over training intervals only. "
             "Energy per successful policy includes the whole process and divides by "
             "the number of policies meeting the task threshold. Report medians only when "
             "all relevant intervals are covered. Sampled peak power is the maximum of the "
             "training samples on covered runs. These figures cannot establish accelerator-only "
             "energy efficiency.",""]
    text += table("Task|Training coverage|Process coverage|Median W training|Max W training|Median J/M|Median J/success")
    for r in main:
        x,arr = record(r),r["rows"]
        train = [v["sensor"]["active"] for v in arr if v["sensor"].get("active")]
        whole = sum(bool(v["sensor"].get("process")) for v in arr)
        watts = median(v["avg_W"] for v in train) if len(train)==len(arr) else None
        text.append(row(LABELS[r["task"]],f"{len(train)}/{len(arr)}",f"{whole}/{len(arr)}",
                        num(watts),num(max((v["peak_W"] for v in train),default=None)),
                        num(x.get("J_per_M"),3),num(x.get("J_per_solved"),3)))
    text += ["","## Empty-8 execution controls","",
             "The separate path comparison "
             "used three timing repetitions per variant. Every release, direct and "
             "feature-only variant of the same recipe agreed on all checkpoint "
             f"records ({paths['overlaps']:,} matched pairs across model sizes). "
             "The one-pass control has one minibatch and an on-policy ratio of one "
             "during the update. Its higher rate cannot substitute for the "
             "registered two-pass PPO result.",""]
    text += table("Hidden|Layers|Precision|Epochs|Path|M/s|Training s|Through exit s|Win rate")
    for label,width,layers,bits,epochs,method in (
            ("direct",16,1,16,2,"Direct"),("features",16,1,16,2,"Features"),
            ("release",16,1,16,2,"Projection"),("float",16,1,32,2,"Projection"),
            ("large-direct",64,2,16,2,"Direct"),("large",64,2,16,2,"Projection"),
            ("single-pass",16,1,16,1,"Projection")):
        x = record(paths,variant=label)
        text.append(row(width,layers,"FP"+str(bits),epochs,method,num(x["sps"]/1.e6),
                        num(x["train_s"],3),num(x["process_s"],3),pct(x["success"])))
    text += ["","## Isolated kernel costs","",
             "MSL command execution time in milliseconds and percent of the total "
             "excluding initialization. Each profile uses 8,192 training decisions "
             "per learner and no evaluation. Separate command buffers perturb "
             "scheduling. The measured wall clock above remains the training metric. "
             "Rollout includes forward inference and any feature or projection table "
             "generation. Recompute covers additional forward passes for PPO replay.",""]
    text += table("Task|Path|Total ms|Rollout|Recompute|GAE + loss|Backward|Optimizer")
    for r in profiles:
        for v in sorted(r["rows"],key=lambda x:x["variant"]):
            p = v["profile"]
            total = 1.e3*sum(x[1] for k,x in p.items() if k!="initialize")
            text.append(row(link(r),v["variant"],num(total,2),
                             *[f"{total*frac:.2f} ({frac:.1%})" for frac in stages(p).values()]))
    text += ["","The 21 path runs and 14 previously profiled cases matched the "
             f"[original builds](../PERFORMANCE.md) on all {data['matches']:,} "
             "corresponding non-clock policy records. Every individual "
             "initialization digest matched. The eight additional task profiles "
             "are new measurements.","",
             "## Reproduction","",
             f"Engine fingerprint `{SOURCE}`. Binary SHA-256 `{paths['binary']}`. "
             "See the [control and collection commands](SUSTAINED.md#reproduction).",""]
    return "\n".join(text)


def figure(data,dest,png):
    from figures import theme, header, export, key, INK, TEAL, NAVY, SUB, PALE, GOLD, plt
    theme()
    dest.mkdir(parents=True,exist_ok=True)
    _,_,main = groups(data)
    fig,axes = plt.subplots(1,3,figsize=(15.4,9.2),gridspec_kw=dict(width_ratios=[1.25,1,.88]))
    fig.subplots_adjust(top=.777,bottom=.12,right=.957,left=.165,wspace=.22)
    header(fig,"How long did 512 independent policies take to train?",
           "Base Apple M4   /   350 processes   /   512 million training decisions per launch   /   Seven evaluations of 100 games per policy")
    fig.legend(handles=[key("Median training",NAVY,"s"),key("Median through exit",TEAL),
                        key("Worst exit",GOLD,"|"),key("First ten",SUB,"s"),key("Last ten",NAVY,"o")],
               loc="center left",bbox_to_anchor=(.155,.847),ncols=5)
    top = max(r["process_s"] for t in main for r in t["rows"])
    speed = max(x["sps"]/1.e6 for t in main for x in t["rows"])
    for col,a in enumerate(axes):
        a.set_ylim(len(main)-.55,-.45)
        a.set_yticks(range(len(main)),LABELS if col==0 else [])
        a.tick_params(axis="y",labelcolor=INK,pad=12,labelsize=11)
        a.grid(axis="x")
        for i in range(1,len(main),2):
            a.axhspan(i-.5,i+.5,color=PALE,ec="none",zorder=-2)
    axes[0].set_title("Seconds per launch",pad=14)
    axes[1].set_title("Million training decisions/s",pad=14)
    axes[2].set_title("Peak physical memory (MB)",pad=14)
    axes[0].set_xlim(0,max(61,1.07*top))
    axes[1].set_xlim(0,speed*1.09)
    axes[2].set_xlim(0,max(record(r)["peak"]/1.e6 for r in main)*1.23)
    for i,r in enumerate(main):
        x = record(r)
        v = [item["process_s"] for item in r["rows"]]
        axes[0].plot([min(v),max(v)],[i,i],lw=2,color=SUB)
        axes[0].scatter(x["train_s"],i-.08,s=30,marker="s",color=NAVY,zorder=3)
        axes[0].scatter(x["process_s"],i+.08,s=34,color=TEAL,zorder=4)
        axes[0].plot([max(v)]*2,[i-.2,i+.2],lw=1.7,color=GOLD,zorder=5)
        first,last = [x[k]/1.e6 for k in ("first10_sps","last10_sps")]
        axes[1].plot([first,last],[i-.09,i+.09],lw=1.7,color=SUB)
        axes[1].scatter(first,i-.09,s=30,color=SUB,marker="s",zorder=3)
        axes[1].scatter(last,i+.09,s=34,color=NAVY,zorder=4)
        axes[1].text(max(first,last)+speed*.034,i,f"{last:.1f}",va="center",fontsize=9.1)
        peak = x["peak"]/1.e6
        axes[2].barh(i,peak,height=.43,color=TEAL)
        axes[2].text(peak+17,i,f"{peak:.0f}",fontsize=9.5,va="center")
    export(fig,dest,"stability","Horizontal lines show the range of process times. Rates are medians over consecutive groups of ten. "
           "Each task used 20 launches, except Empty 8 with 50.",png)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("--figures",type=Path)
    p.add_argument("--png",action="store_true")
    opt = p.parse_args()
    data = json.loads(opt.data.read_text())
    with opt.report.open("x") as f:
        f.write(report(data))
    if opt.figures:
        figure(data,opt.figures,opt.png)
    print("Saved",opt.report)

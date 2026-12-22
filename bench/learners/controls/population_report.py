"""Render trained-model outcomes, paired bounds and timing from population_audit."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from campaign import PRIMARY
from tables import LABELS, ci, num, pct, row, table
from validate import insist

BUDGETS = (100_000,1_000_000)
NAMES = {"metal":"Metal","matched":"JAX"}


def index(data):
    insist(data["replay"] and not data["pilot"] and data["learners"]==512,"need the full replay")
    insist(data["replicates"]==20_000 and data["games"]==1_228_800 and
           data["control_games"]==614_400,"wrong cohort")
    records = {(r["task"],r["decisions"]//r["n"],r["mode"]):r for r in data["records"]}
    pairs = {(p["task"],p["budget"]):p for p in data["paired"]}
    insist(len(data["records"])==len(records)==24 and len(data["paired"])==len(pairs)==12,"duplicates")
    for b in BUDGETS:
        for t in PRIMARY:
            for engine in NAMES:
                item = records[t,b,engine]
                insist(item["n"]==512 and item["envs"]==8192 and item["decisions"]==512*b
                       and item["updates"]==512*b//400 and item["clock_ok"],"work",t,b,engine)
                insist(item["goal"]==pairs[t,b]["goal"],"gate",t,b)
    return records,pairs


def label(b):
    return "1M" if b==1_000_000 else "100K"


def archive(r,extension="jsonl.gz"):
    return f'[{NAMES[r["mode"]]}](../raw/population/{r["label"]}.{extension})'


def instruments(data,records):
    max_clock = max(abs(r["clock_error_ms"]) for r in data["records"])*1000.
    lines = ["## Timing and throughput","",
             "Each row is one fresh process on a used system. Both programs start 8,192 "
             "worlds and train 512 policies together. The 100K and 1M schedules perform "
             "51.2M and 512M decisions respectively, with 128,000 and 1,280,000 "
             "optimizer updates in total. Resets, optimizer reuse and evaluation games "
             "do not add decisions. The process clock includes exports and teardown. "
             "The verified clock continues through model loading and independent CPU "
             "scoring. Final archive compression is outside both clocks. Each training "
             "clock includes all GPU or XLA synchronization and the associated rollout "
             "logging. Metal initializes the worlds during setup. The compiled JAX call "
             "includes its own initialization and the CPU callbacks. See [timing details]"
             "(../navix_compare/PLAN.md) for the remaining differences.","",
             "M/s means millions of actual training decisions per second. The next "
             "column divides the same rate by 512. Policies per minute counts training "
             "completions regardless of score. A dash in the target column means the "
             "population missed its average success target at the only measured endpoint, "
             "so the observation is right-censored. No earlier passage is inferred. "
             "Each engine name links to the complete clock and power records.",""]
    lines += table("Task|Steps each|Path|Compile s|Train s|Exit s|CPU eval s|Verified s|At target s|M/s|Each /s|Policies/min")
    for b in BUDGETS:
        for t in PRIMARY:
            for engine in NAMES:
                r = records[t,b,engine]
                clocks = [num(r[k],3) for k in ("compile_s","train_s","launch_to_exit_s",
                                                "eval_s","through_score_s","target_s")]
                lines.append(row(LABELS[t],label(b),archive(r),*clocks,
                                 num(r["sps"]/1e6,3),num(r["per_learner_sps"],1),num(r["policies_per_min"],1)))
    lines += ["",f"All 24 training clocks passed. The maximum disagreement was {max_clock:.3f} µs "
              "between reported training seconds and their timer brackets. The Metal "
              "comparison uses raw uptime. JAX training seconds are derived from the "
              "logged endpoints. These are individual timings. Resampling learners in "
              "the same invocation cannot estimate timing uncertainty. Repeated warm "
              "measurements apply to another workload.","",
              "## Memory, pressure and energy","",
              "All sizes use decimal MB. The Metal task footprint, Metal allocations and "
              "process peak resident set size (RSS) overlap. The JAX export peak includes "
              "serializing weights after training. RSS per model divides the training "
              "process peak RSS by 512. Memory pressure and swap-out page increments are "
              "system-wide. Power comes from PSTR without idle subtraction. The training "
              "mean and joules per million refer to synchronized training only. The last "
              "two columns cover launch through CPU scoring, charging for every failed "
              "learner. A dash marks a missing measure or an undefined denominator.",""]
    lines += table("Task|Steps each|Path|RSS|RSS each|Footprint|Metal|Export RSS|Pressure|Swap pages|Train W|J / M|Verified J|J / solved")
    for b in BUDGETS:
        for t in PRIMARY:
            for engine in NAMES:
                r = records[t,b,engine]
                a = r["training_energy"]
                e = r["process_energy"]
                peaks = [num(r[k]/1e6,2) if k in r else "—" for k in
                         ("peak_rss","bytes_per_learner","peak_footprint","peak_metal","export_peak_rss")]
                lines.append(row(LABELS[t],label(b),NAMES[engine],*peaks,r["max_pressure"],
                                 r["system_swapouts"],num(a["avg_W"] if a else None),
                                 num(1.e6*a["J"]/r["decisions"] if a else None,3),
                                 num(e["J"] if e else None,1),num(r["J_per_solved"],3)))
    return lines


def comparisons(data,records,pairs):
    lines = ["## Before the first update","",
             "The controls use the same starting weights and the same 100 held-out "
             "episodes per policy as both independent schedules. Positive rewards count "
             "as wins. Initial policy scores measure advantages due to the observation "
             "basis and starting weights separately from subsequent learning.",""]
    lines += table("Task|Success target|Uniform return|Uniform wins|Initial return|Initial wins|Meets target at init")
    for t in PRIMARY:
        a = data["initial"][str(t)]
        start = a["initial"]["wins"]["mean"]
        gate = pairs[t,100_000]["goal"]
        lines.append(row(f"[{LABELS[t]}](../raw/population/initial-{t}.npz)",pct(gate),
                         num(a["uniform"]["reward"]["mean"],4),pct(a["uniform"]["wins"]["mean"]),
                         num(a["initial"]["reward"]["mean"],4),pct(start),"yes" if start>=gate else "no"))
    lines += ["","## Trained policies","",
              "Success averages the 512 win fractions. The goal count applies the "
              "same target to each model. The lower decile is the mean of the worst "
              "52 policies ranked on each metric separately. The return change is "
              "relative to the initial mean. The path links contain all per-policy "
              "seeds, game returns, lengths and boundary flags.",""]
    lines += table("Task|Steps each|Path|Mean return|Median|SD|Bottom 10%|Change|Wins|Bottom 10% wins|At goal|Zero wins")
    for b in BUDGETS:
        for t in PRIMARY:
            start = data["initial"][str(t)]["initial"]["reward"]["mean"]
            for engine in NAMES:
                r = records[t,b,engine]
                s = r["outcomes"]
                reward = s["reward"]
                stats = [num(reward[k],4) for k in ("mean","median","sd","worst_decile")]
                lines.append(row(LABELS[t],label(b),archive(r,"npz"),*stats,
                                 f'{r["mean_return"]-start:+.4f}',pct(r["success"]),
                                 pct(s["wins"]["worst_decile"]),r["solved"],s["zero"]))
    lines += ["","## Paired non-inferiority","",
              "Each row tests the named path against the other one. Success differences "
              "are percentage points, and return ratios divide population means. The "
              "two-sided intervals use 20,000 paired bootstrap samples of whole policies "
              "with their original evaluation games. Both arms must first reach the "
              "mean success target and exceed uniform return. A pass then requires a "
              "success lower bound of at least −2 points and a return ratio lower bound "
              "of at least 0.98. Report a ratio interval only with a strictly positive "
              "denominator in all bootstrap samples. Unrounded values decide the gates. "
              "Each comparison stands alone. There is no family-wide test.",""]
    lines += table("Task|Steps each|Path|Win diff|95% CI|Return ratio|95% CI|Outcome")
    for b in BUDGETS:
        for t in PRIMARY:
            for engine in NAMES:
                d = pairs[t,b][engine]
                ci95 = d["intervals"]
                lines.append(row(LABELS[t],label(b),NAMES[engine],num(d["difference"]*100,3),
                                 ci(ci95["success_difference"],100,3),num(d["ratio"],4),
                                 ci(ci95["return_ratio"],1,4),d["result"]))
    return lines


def render(data):
    records,pairs = index(data)
    lines = ["# 512 paired PPO learners on the same M4","",
             "[Study design](POPULATION_PLAN.md) · [Run manifest](../raw/population/plan.json) · "
             "[Verify the results](README.md)","",
             "This workload compares MetalPuffer on the integrated GPU with pinned "
             "NAVIX PPO in CPU JAX on the same Apple M4. The JAX training loop uses "
             "a CPU callback to the shared Farama-compatible MiniGrid implementation. "
             "This is a matched game and learning control. It cannot measure relative "
             "accelerator performance or stand in for stock NAVIX throughput.","",
             "At one million decisions, both paths met the absolute targets on all six tasks. "
             "Four also passed both directional comparisons. Metal versus JAX remained "
             "inconclusive on **DoorKey** and **KeyCorridor**. At 100K, only Empty 8 "
             "passed in both directions.","",
             "![Mean success and paired bounds at two budgets](../charts/matched-512.svg)","",
             "## Which quality gates passed?","",
             "Both programs used 512 distinct seeds per task at two separate training "
             "budgets. The same seeds occur in both budgets, with a fresh learning-rate "
             "schedule each time. The 12,288 trained models were exported for common "
             "CPU scoring and replay of 1,228,800 episodes. Another 614,400 episodes "
             "measure the shared initializations and uniform policies.",""]
    lines += table("Steps each|Both clear absolute gate|Metal passes vs JAX|JAX passes vs Metal|Both directions pass")
    for b in BUDGETS:
        block = [pairs[t,b] for t in PRIMARY]
        groups = [sum(p["absolute"] for p in block)]
        groups += [sum(p[k]["result"]=="pass" for p in block) for k in NAMES]
        groups += [sum(all(p[k]["result"]=="pass" for k in NAMES) for p in block)]
        lines.append(row(label(b),*[f"{g}/6" for g in groups]))
    lines += ["","The shared FP32 model uses 176 full-board object and inventory "
              "features, one hidden layer of 32 units, 16 worlds per policy and 50 steps "
              "per lane. DoorKey and KeyCorridor use the same visible interaction prior "
              "on both paths. PPO uses two epochs with fresh advantages and one "
              "minibatch. Initial parameters, environment seed streams and evaluation "
              "games match. The two native action samplers use different random streams. "
              "See the [full-board settings](PLAN.md) and the [paired protocol](POPULATION_PLAN.md).",""]
    lines += comparisons(data,records,pairs)+[""]+instruments(data,records)+[""]
    return "\n".join(lines)


def chart(data,destination,png):
    from figures import plt,theme,header,export,key,TEAL,NAVY,PALE,SUB,INK
    records,pairs = index(data)
    theme()
    fig,axes = plt.subplots(2,2,figsize=(13.5,9.5),gridspec_kw=dict(width_ratios=[1.14,1]))
    fig.subplots_adjust(left=.19,right=.96,bottom=.13,top=.778,hspace=.40,wspace=.19)
    header(fig,"Same games and starting weights, two PPO implementations",
           "Apple M4   /   512 paired policies on each task   /   100 held-out CPU games per policy   /   full-board inputs")
    fig.legend(handles=[key("MetalPuffer · GPU",TEAL),key("NAVIX + callback · CPU",NAVY,"s"),
                        key("Task target",INK,"|"),key("Paired 95% interval",SUB,"o","-")],
               loc="center left",bbox_to_anchor=(.18,.847),ncols=4)
    for j,b in enumerate(BUDGETS):
        left,right = axes[j]
        for a in (left,right):
            a.set_ylim(len(PRIMARY)-.52,-.52)
            a.set_yticks(range(len(PRIMARY)))
            a.set_yticklabels([LABELS[t] for t in PRIMARY] if a is left else [])
            a.tick_params(axis="y",labelcolor=INK,pad=10)
            a.grid(axis="x")
            for i in range(1,len(PRIMARY),2):
                a.axhspan(i-.5,i+.5,color=PALE,ec="none",zorder=-2)
        left.set_title(f"{label(b)} decisions per policy   /   Mean success",loc="left",pad=10)
        left.set(xlim=(-3,103),xticks=[0,20,40,60,80,100],xticklabels=["0","20","40","60","80","100%"])
        right.set_title("Metal minus JAX   /   Percentage points",loc="left",pad=10)
        maxbound = max(abs(x)*100 for t in PRIMARY for x in pairs[t,b]["metal"]["intervals"]["success_difference"])
        cap = max(3,int(1.15*maxbound)+1)
        right.set_xlim(-cap,cap)
        right.axvspan(-2,2,color="#E0EFEC",alpha=.7,zorder=-1)
        right.axvline(0,color=SUB,lw=.95,alpha=.8)
        for i,t in enumerate(PRIMARY):
            p = pairs[t,b]
            left.scatter(100*p["goal"],i,color=INK,marker="|",s=245,lw=1.5,zorder=2)
            for mode,x,color,mark in [("metal",-.135,TEAL,"o"),("matched",.135,NAVY,"s")]:
                left.scatter(records[t,b,mode]["success"]*100,i+x,color=color,marker=mark,
                             s=44,ec="white",lw=.7,zorder=3)
            d = p["metal"]
            lo,hi = d["intervals"]["success_difference"]
            right.plot([100*lo,100*hi],[i,i],color=SUB,lw=1.8)
            right.scatter(100*d["difference"],i,color=SUB,s=32,ec="white",lw=.7,zorder=4)
    export(fig,destination,"matched-512",
           "The shaded band marks ±2 points. Quality also requires absolute success and return criteria. "
           "Each budget starts from the same fresh seeds.",png)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audit",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("--figures",type=Path)
    p.add_argument("--png",action="store_true")
    args = p.parse_args()
    data = json.loads(args.audit.read_text())
    with args.report.open("x") as f:
        f.write(render(data))
    if args.figures:
        args.figures.mkdir(parents=True,exist_ok=True)
        chart(data,args.figures,args.png)

"""Create the initialization and state feature study report from the two audits."""
import argparse
import json
from pathlib import Path

from collect import FACTORS, GATES, POINTS, complete, enabled, key, insist
from tables import LABELS, ci, pct, num, row, table

DISPLAY = {"interaction":"interaction","items":"inventory","history":"history","bias":"bias"}


def title(r):
    factors = [DISPLAY[f] for f in r["factors"]]
    return " + ".join(factors) if factors else "none"


def columns(r,pilot=False):
    folder = "ablation-pilot" if pilot else "ablation"
    t,m = r["task"],r["mask"]
    label = title(r)
    if m==complete(t):
        label = "**"+label+"**"
    return f'[{LABELS[t]}](../raw/{folder}/{key(t,m)}.jsonl.gz)',label


def check(d,pilot):
    n,k = (3,3) if pilot else (512,100)
    expected = [(t,m) for t in FACTORS for m in range(complete(t)+1)]
    insist(d["pilot"]==pilot and d["resamples"]==20_000 and d["jobs"]==20*(k+3)
           and d["comparisons"]==20*k*7,"experiment counts")
    insist([(r["task"],r["mask"]) for r in d["rows"]]==expected,"condition set")
    for r in d["rows"]:
        t,m = r["task"],r["mask"]
        insist(r["n"]==n and r["n_solo"]==k and r["factors"]==enabled(t,m)
               and r["gate"]==GATES[t] and r["summary"]["faults"]==0,"condition",t,m)
        insist([s["at"] for s in r["curve"]]==list(POINTS) and
               r["summary"]["training_decisions"]==1_000_000*n,"budget",t,m)
        for field in ("checks","solo_checks"):
            insist([a["at"] for a in r[field]]==[100_000,1_000_000],"checkpoints")


def decision(c):
    if not c["absolute"]:
        return "absolute miss"
    if c["passes"]:
        return "pass"
    if (c["ci"]["return_ratio"] is not None and c["ci"]["return_ratio"][1]<.98
        or c["ci"]["success_difference"][1]<-.02):
        return "loss"
    return "inconclusive"


def learning(rows,pilot):
    lines = table("Task|Enabled|Uniform|Initial|100K|1M|At goal|No wins|Lowest decile|Mean return|Δ from initial [95% CI]")
    for r in rows:
        final = r["curve"][-1]
        metrics = final["metrics"]
        chk = r["checks"][1]
        lines.append(row(*columns(r,pilot),
                         pct(r["uniform"]["eval_success"]["mean"]),
                         pct(r["initial"]["eval_success"]["mean"]),
                         pct(r["curve"][2]["metrics"]["eval_success"]["mean"]),
                         pct(metrics["eval_success"]["mean"]),final["met"],final["zero"],
                         pct(metrics["eval_success"]["worst_decile"]),num(metrics["eval_return"]["mean"],4),
                         num(chk["vs_initial"],4)+" "+ci(chk["ci"]["return_vs_initial"],1,4)))
    return lines


def contrast(rows,idx):
    lines = table("Task|Enabled|Return ratio|95% CI|Win Δ (pp)|95% CI|Vs full|Solo wins|Paired vs solo")
    for r in rows:
        a,b = r["checks"][idx],r["solo_checks"][idx]
        vs = decision(a) if r["mask"]!=complete(r["task"]) else "reference"
        lines.append(row(*columns(r),num(a["ratio"],4),ci(a["ci"]["return_ratio"],1,4),
                         num(a["difference"]*100,2),ci(a["ci"]["success_difference"],100,2),vs,
                         pct(b["sequential_success"]),decision(b)))
    return lines


def hardware(rows):
    lines = table("Task|Enabled|Inputs|Parameters|Updates|Training s|M/s|Eval s|Verified s|Exit s|Peak MB|J/M")
    for r in rows:
        c,s = r["config"],r["summary"]
        power = r["energy"].get("active")
        energy = power["J"]*1.e6/s["training_decisions"] if power else None
        lines.append(row(*columns(r),c["inputs"],f'{c["parameters"]:,}',f'{s["optimizer_updates"]:,}',
                         num(s["train_s"],3),num(s["sps"]/1e6),num(s["eval_s"],3),
                         num(r["curve"][-1]["verified_s"],3),num(r["process_s"],3),
                         num(s["peak_footprint"]/1e6,1),num(energy,3)))
    return lines


def report(pilot,data):
    rows = data["rows"]
    stripped = [r for r in rows if not r["mask"]]
    def count(i):
        return sum(r["checks"][i]["passes"] for r in stripped)
    reference = [r for r in rows if r["mask"]==complete(r["task"])]
    gains = sum(r["checks"][-1]["ci"]["return_vs_initial"][0]>0 for r in reference)
    lines = ["# How much do initialization and state features matter?","",
             f"With all listed factors removed, **{count(0)}/5** tasks passed the paired "
             f"comparison against the full recipe at 100K and **{count(1)}/5** at 1M. "
             f"On **{gains}/5** full recipes the 1M interval for improvement in "
             "mean return over the untrained policy was strictly positive.","",
             "[Predeclared study](PLAN.md) · [Engine study](../QUALITY.md) · "
             "[Raw data](../raw/ablation) · [Reproduction](README.md)","",
             f"All {data['comparisons']:,} paired non-clock checkpoint records agreed "
             "between standalone and concurrent training within a condition. Each "
             "condition used 512 learners, with the first 100 also trained alone. "
             "There are 2,560 distinct training seeds, reused across conditions "
             f"within each task. The {data['jobs']:,} commands include the uniform "
             "and untrained controls. Across those commands the trainer made "
             f"{data['training']:,} training decisions and evaluated {data['games']:,} "
             "games. No numerical failures were recorded. Identical outcomes can still "
             "miss the absolute quality thresholds.","",
             "**Two maze controls are duplicates.** The 20 combinations of flags produce "
             "18 different initializations and feature settings. Interaction initialization "
             "already sets the Obstructed Maze biases to the same values as its explicit "
             "bias argument. Omitting that argument while retaining interaction therefore "
             "repeats two models, with and without item memory. The [zero-bias control]"
             "(BIAS.md) measures the two missing combinations separately.","",
             "![How task options change success across three checkpoints](../charts/ablations.svg)","",
             "## Reading the comparisons","",
             "* **Interaction** initializes trainable weights for visible spatial and "
             "object features. **Bias** explicitly sets initial action logits. **Inventory** "
             "estimates the held object from public observations and previous actions. "
             "**History** adds summaries of earlier observations to the learned MinGRU.",
             "* Bold marks the registered recipe. **None** removes the listed factors "
             "only. It retains the same spatial encoder family, PPO hyperparameters, "
             "zero-initialized value head and, on Memory, learned recurrent state. "
             "Removing state features also changes the number and initialization of "
             "input weights. Comparisons reflect the whole recipe change.",
             "* The task-specific settings were developed together. Removing one "
             "without retuning measures dependence on it within that recipe. Different "
             "settings could yield different results.","",
             "## Learning in the 512-policy populations","",
             "Uniform, initial, 100K and 1M are mean win rates, each over 51,200 "
             "episodes. At goal counts individual policies attaining their task's "
             "target at 1M. The lowest decile averages the 52 lowest win rates. "
             "Returns and changes in return use the same policy pairs at 1M. "
             "Each row links to its compressed command and result log.",""]
    lines += learning(rows,False)
    lines += ["","## Paired quality checks","",
              "Return ratios and win-rate differences compare the row to the full "
              "recipe on 512 paired seeds. The last two columns use the first 100 "
              "paired seeds within each row's own recipe. Success is identical to "
              "standalone training on that subset. Passing requires both mean success "
              "targets, both mean returns above uniform, and lower 95% bounds of 0.98 "
              "on the ratio of mean returns and −2 percentage points on the difference "
              "in mean success. A loss places an upper bound below a margin. Intervals "
              "resample policies 20,000 times and are pointwise. A reference row is "
              "the denominator and must meet the same absolute criteria in each contrast.","",
              "### 100K decisions per learner",""]
    lines += contrast(rows,0)
    lines += ["","### 1M decisions per learner",""]
    lines += contrast(rows,1)
    lines += ["","## Work performed","",
              "Each row is one run of 512 learners at 16 environments each. The "
              "training rate includes all PPO passes, counting each decision once. "
              "The launch-through-score clock includes seven evaluations and exit "
              "also includes teardown. Memory is physical process footprint. Energy "
              "uses the PSTR system sensor integrated over training, in joules per "
              "million decisions. A dash indicates insufficient coverage.",""]
    lines += hardware(rows)
    lines += ["","## Functional pilot","",
              f"Each pilot condition used three policies and three standalone checks. "
              f"All {pilot['comparisons']:,} corresponding checkpoint pairs matched. "
              "Pilot scores did not select any conditions. Treat these small-sample "
              "estimates separately. The bottom decile here is the worst policy.",""]
    lines += learning(pilot["rows"],True)
    return "\n".join(lines+[""])



def figure(data,dest,png):
    from figures import theme, header, export, INK, NAVY, GOLD, TEAL, SUB, PALE, plt
    theme()
    dest.mkdir(exist_ok=True,parents=True)
    rows = data["rows"]
    fig,axes = plt.subplots(1,3,figsize=(15.8,10.5))
    fig.subplots_adjust(top=.821,bottom=.11,left=.361,right=.94,wspace=.30)
    header(fig,"Which policies learned without extra initialization or memory?",
           "Percent of games won   /   512 policies per row   /   100 independent episodes per policy   /   Black ticks mark the task target")
    centers = []
    i = 0
    for t in FACTORS:
        n = complete(t)+1
        centers.append((i+(n-1)/2,LABELS[t]))
        i += n
    for col,(name,color) in enumerate(zip(("Before training","100K decisions","1M decisions"),(GOLD,NAVY,TEAL))):
        a = axes[col]
        a.set_title(name,pad=16)
        a.set(xlim=(-.02,1.17),xticks=[0,.25,.5,.75,1],
              xticklabels=["0","25","50","75","100%"],ylim=(len(rows)-.5,-.5),yticks=[])
        a.grid(axis="x")
        a.tick_params(axis="x",pad=8)
        a.set_axisbelow(True)
        if col==0:
            tr = a.get_yaxis_transform()
            a.text(-1.77,1.03,"Task",transform=a.transAxes,weight="bold",va="bottom")
            a.text(-.04,1.03,"Enabled options",transform=a.transAxes,weight="bold",va="bottom",ha="right")
            for at,label in centers:
                a.text(-1.77,at,label,transform=tr,va="center",weight="bold",fontsize=10.5)
        for i,r in enumerate(rows):
            t = r["task"]
            if list(FACTORS).index(t)%2:
                a.axhspan(i-.5,i+.5,facecolor=PALE,edgecolor="none",zorder=-2)
            v = r["initial"]["eval_success"]["mean"] if not col else (
                r["curve"][2 if col==1 else -1]["metrics"]["eval_success"]["mean"])
            full = r["mask"]==complete(t)
            if col==0:
                a.text(-.04,i,title(r),transform=tr,ha="right",va="center",color=INK if full else SUB,
                       fontsize=10.2,weight="bold" if full else "normal")
            a.barh(i,v,height=.38,color=color,alpha=1 if full else .74,linewidth=0)
            a.plot([r["gate"]]*2,[i-.28,i+.28],color=INK,linewidth=1.35)
            a.text(1.18,i,(">99.9" if .9995<=v<1 else "<0.1" if 0<v<.0005 else f"{100*v:.1f}"),
                   va="center",ha="right",fontsize=9.6,color=INK if full else SUB)
    export(fig,dest,"ablations",
           "Bold rows use the full recipe. On Obstructed Maze, interaction already sets the same biases as the explicit bias option. "
           "Labels give percentages.",png)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot",type=Path)
    p.add_argument("confirmation",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("--figures",type=Path)
    p.add_argument("--png",action="store_true")
    args = p.parse_args()
    initial,final = [json.loads(f.read_text()) for f in (args.pilot,args.confirmation)]
    check(initial,True)
    check(final,False)
    with args.report.open("x") as f:
        f.write(report(initial,final))
    if args.figures:
        figure(final,args.figures,args.png)
    print("Saved",args.report)

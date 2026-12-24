"""Generate the late-epoch study tables and side-by-side learning curves."""
import argparse
import json
from pathlib import Path

from study import ORDER, POINTS, TASKS, GATES, insist
from tables import LABELS, ci, num, pct, row, table

ARMS = {"fixed":"Fixed","scheduled":"Scheduled"}


def validate(d,pilot):
    insist(d["pilot"]==pilot and d["replicates"]==20_000,"wrong analysis")
    insist([r["task"] for r in d["rows"]]==list(ORDER),"wrong task order")
    n = 32 if pilot else 512
    for r in d["rows"]:
        insist(r["n"]==n and r["gate"]==GATES[r["task"]] and r["prefix"]==3*n and
               r["solo"]==(0 if pilot else n*7) and r["jobs"]==(4 if pilot else 516),"cohort")
        insist(len(r["comparisons"])==(2 if pilot else 4),"comparisons")
        for name in ARMS:
            v = r["arms"][name]
            insist([p["at"] for p in v["curve"]]==list(POINTS),"evaluation")
            s = v["summary"]
            insist(s["training_decisions"]==n*1_000_000 and s["faults"]==0,"training")
            early = 3 if r["task"]==5 else 4
            late = 2 if name=="scheduled" else early
            insist(s["gradient_samples"]==n*(100_000*early+900_000*late),"gradient count")


def arm_rows(data):
    for r in data["rows"]:
        t = r["task"]
        folder = "epochs-pilot" if data["pilot"] else "epochs-confirm"
        name = f'[{LABELS[t]}](../raw/{folder}/{TASKS[t]}.jsonl.gz)'
        for key,label in ARMS.items():
            a = r["arms"][key]
            yield t,name,label,a,a["curve"][-1]


def quality(data):
    lines = table("Task|Schedule|100K wins|1M wins|At goal|No wins|Bottom 10% wins|Mean return|Median|SD|Bottom 10% return")
    for task,name,label,a,p in arm_rows(data):
        scores = [num(p["reward"][k],4) for k in ("mean","median","sd","worst_decile")]
        lines.append(row(name,label,pct(a["curve"][2]["wins"]["mean"]),pct(p["wins"]["mean"]),
                         p["solved"],p["zero"],pct(p["wins"]["worst_decile"]),*scores))
    return lines


def quality_bounds(data):
    lines = table("Task|Budget|Reference|Success diff|95% CI|Return ratio|95% CI|Absolute|Quality check")
    for r in data["rows"]:
        for comp in r["comparisons"]:
            label = "Fixed batch" if comp["reference"]=="fixed" else "Scheduled solo"
            q = comp["intervals"]
            check = "pass" if comp["passes"] else "inconclusive"
            if not comp["absolute"]:
                check = "absolute miss"
            elif q["return_ratio"] and q["return_ratio"][1]<.98:
                check = "return loss"
            elif q["success_difference"][1]<-.02:
                check = "success loss"
            lines.append(row(LABELS[r["task"]],"100K" if comp["at"]==100_000 else "1M",label,
                             num(comp["difference"]*100,3),ci(q["success_difference"],100,3),
                             num(comp["ratio"],4),ci(q["return_ratio"],1,4),
                             "yes" if comp["absolute"] else "no",check))
    return lines


def times(data):
    lines = table("Task|Schedule|Updates|Gradient samples|Train s|M/s|Each /s|Policies/min|Other setup s|Compile s|Eval s|Verified s|Exit s")
    for task,name,label,a,p in arm_rows(data):
        s = a["summary"]
        init = a["start"]
        setup = init["ready_s"]-init["compile_s"]
        lines.append(row(name,label,f'{s["optimizer_updates"]:,}',f'{s["gradient_samples"]:,}',
                         num(s["train_s"],3),num(s["sps"]/1e6),num(s["per_learner_sps"],1),
                         num(60*s["sps"]/1e6,1),num(setup,3),num(init["compile_s"],3),
                         num(s["eval_s"],3),num(p["verified_s"],3),num(a["exit_s"],3)))
    return lines


def summary(data):
    lines = ["Each count uses all three tasks. One fresh launch per arm and task measures "
             "this run only. A faster schedule can miss its quality check.",""]
    lines += table("Schedule|Clock|Under 60 s|Under 30 s|Under 10 s")
    for key,label in ARMS.items():
        trials = [r["arms"][key] for r in data["rows"]]
        for clock,seconds in (("Training",lambda v:v["summary"]["train_s"]),
                              ("Verified",lambda v:v["curve"][-1]["verified_s"]),
                              ("Exit",lambda v:v["exit_s"])):
            lines.append(row(label,clock,*[f"{sum(seconds(v)<lim for v in trials)}/3" for lim in (60,30,10)]))
    lines += ["","Training time savings are relative to the original fixed-epoch settings. "
              "The last columns count both gates against both controls using the same "
              "paired seeds. They refer to statistical checks, independent of timing.",""]
    lines += table("Task|Training s saved|Reduction|Schedule under 30 s|100K quality|1M quality")
    for r in data["rows"]:
        x,y = (r["arms"][k]["summary"]["train_s"] for k in ARMS)
        passed = [sum(p["passes"] for p in r["comparisons"] if p["at"]==at) for at in (100_000,1_000_000)]
        lines.append(row(LABELS[r["task"]],num(x-y,3),pct(1-y/x),"yes" if y<30 else "no",
                         *[f"{n}/2" for n in passed]))
    return lines


def costs(data):
    lines = ["All memory sizes are decimal MB. The two memory counters overlap. Power and "
             "energy are local PSTR estimates without idle subtraction. Joules per solved "
             "policy include all costs through process exit and all unsuccessful learners. "
             "The throughput denominator for energy per million is training decisions "
             "only. Missing sensor coverage gives a dash.",""]
    lines += table("Task|Schedule|Footprint|Metal|Mean training W|J / M|J through exit|J / solved|Peak thermal state")
    for task,name,label,a,p in arm_rows(data):
        s,e = a["summary"],a["energy"]
        active,process = e.get("active"),e.get("process")
        lines.append(row(name,label,num(s["peak_footprint"]/1.e6,1),num(s["peak_metal"]/1.e6,1),
                         num(active["avg_W"] if active else None),
                         num(1e6*active["J"]/s["samples"] if active else None,3),
                         num(process["J"] if process else None),
                         num(process["J"]/p["solved"] if process and p["solved"] else None,3),
                         num(e.get("worst_thermal"),0)))
    lines += ["","The solo controls use exactly the same per-policy scheduled workload and "
              "seven checkpoints. The times sum all 512 single-learner processes, including "
              "outliers. The last column gives the largest single-process footprint.",""]
    lines += table("Task|Solo training s|Solo exit s|Solo max MB")
    for r in data["rows"]:
        a = r["single_cost"]
        lines.append(row(LABELS[r["task"]],num(a["train_s"]),num(a["exit_s"]),num(a["peak"]/1.e6,1)))
    return lines


def curves(data):
    lines = ["Entropy and gradient norm are per-learner diagnostics from the last update at "
             "the indicated checkpoint. Each entry is the across-policy mean. The first "
             "observed target is the earliest checkpoint whose population win rate meets "
             "the fixed absolute target. A dash indicates censoring at the final checkpoint.",""]
    lines += table("Task|Schedule|Step target|Verified s at target|100K entropy|1M entropy|100K gradient|1M gradient")
    for task,name,label,a,p in arm_rows(data):
        early = a["curve"][2]
        hit = next((x for x in a["curve"] if x["wins"]["mean"]>=GATES[task]),None)
        lines.append(row(name,label,f'{hit["at"]:,}' if hit else "—",
                         num(hit["verified_s"] if hit else None,3),
                         *[num(x[k]["mean"],5) for k in ("entropy","grad_norm") for x in (early,p)]))
    return lines


def report(pilot,data):
    validate(pilot,True)
    validate(data,False)
    identical = sum(r["prefix"] for r in data["rows"])
    singles = sum(r["solo"] for r in data["rows"])
    games = sum(r["trained_eval_games"] for r in data["rows"])
    failed = [(LABELS[t],at,ref) for name,at,ref in data["misses"] for t in ORDER if TASKS[t]==name]
    conclusion = " ".join(f"{name} missed the quality gate at {at:,} decisions "
                          f"against the {ref} control." for name,at,ref in failed)
    if not failed:
        conclusion = "All 12 comparisons passed their gates."
    lines = ["# Two PPO passes after 100,000 decisions","",
             "[Protocol](PLAN.md) · [Reproduction](README.md) · [Pilot records](../raw/epochs-pilot) "
             "· [Confirmation records](../raw/epochs-confirm) · [Original quality study](../QUALITY.md)","",
             "This separate experiment changes the amount of PPO optimization. "
             "The fixed arm uses three epochs on KeyCorridor and four on the other "
             "two tasks. The scheduled arm drops to two after 100K decisions. "
             "Both collect all one million decisions per policy. The first 100K records "
             f"matched in all {identical:,} checkpoint comparisons. The scheduled batch "
             f"matched its standalone controls in all {singles:,} comparisons through 1M. "
             +conclusion,"",
             "![Return and success over training](../charts/epochs.svg)","",
             "## Timing and quality decisions",""]
    lines += summary(data)+["","## Outcomes at 512 learners","",
              "Both launches on each task train 512 new policies across 8,192 worlds. "
              f"Each uses seven evaluations of 100 games per model, for {games:,} "
              "games across the three trained arms. Policies share evaluation keys across "
              "checkpoints and arms. The win columns give mean success. At-goal and "
              "zero-win counts use 1M results. Bottom deciles are means over the lowest "
              "52 scores for that metric. All 1M policies contribute to the statistics.",""]
    lines += quality(data)+["","## Paired 95% intervals","",
              "The scheduled population is the test arm. The reference is either the "
              "original fixed-epoch batch or separately trained scheduled policies. "
              "Success differences are in percentage points. Compare the ratio of "
              "mean returns with 0.98 and the win difference with −2 points using the "
              "lower ends of 20,000 paired bootstrap intervals. Both means also have to "
              "meet the original success target and outperform uniform return. A return "
              "loss label requires the upper interval endpoint below 0.98. Each test "
              "is interpreted separately.",""]
    lines += quality_bounds(data)+["","## Work and synchronized times","",
              "Updates and gradient samples include all 512 optimizers, including "
              "the shorter rollouts at evaluation marks. M/s counts each training "
              "decision once, irrespective of reuse for gradient updates. Policies "
              "per minute is a training rate, including learners missing the target. "
              "Other setup includes device and allocation time. Verified time begins "
              "just before launch and ends with the last reported GPU evaluation.",""]
    lines += times(data)+["","## Resource use",""]+costs(data)
    lines += ["","## Learning diagnostics",""]+curves(data)
    lines += ["","## Functional pilot with 32 policies","",
              "The separate pilot required the original and scheduled cohorts to "
              "clear the mean success targets at 1M. Both passed, with all 288 "
              "early records matching. The exploratory Obstructed Maze return result "
              "fell below the 2% requirement. We kept the single predeclared "
              "schedule unchanged. Pilot lower deciles contain four learners.",""]
    lines += quality(pilot)+[""]+quality_bounds(pilot)+[""]+times(pilot)+[""]
    return "\n".join(lines)


def chart(data,where,png):
    from figures import plt,theme,header,export,key,TEAL,NAVY,INK,SUB
    theme()
    fig,axes = plt.subplots(2,3,figsize=(14,9.2))
    fig.subplots_adjust(left=.084,right=.96,bottom=.136,top=.772,hspace=.36,wspace=.22)
    header(fig,"Fewer PPO passes after the first 100K decisions",
           "Base M4   /   512 paired policies per task   /   100 evaluation episodes per checkpoint   /   training clocks include all optimization")
    fig.legend(handles=[key("Fixed epochs",NAVY,"o","-"),key("Two late epochs",TEAL,"s","--"),
                        key("Mean success gate",SUB,"",":")],
               loc="center left",bbox_to_anchor=(.075,.845),ncols=3)
    for j,r in enumerate(data["rows"]):
        upper,lower = axes[:,j]
        upper.set_title(LABELS[r["task"]],loc="left",pad=12)
        upper.axhline(r["gate"],color=SUB,lw=1.25,ls=":")
        for a in (upper,lower):
            a.grid(axis="both")
            a.set_ylim(0,1.04)
        for k,color,mark,line in (("fixed",NAVY,"o","-"),("scheduled",TEAL,"s","--")):
            series = r["arms"][k]["curve"]
            style = dict(color=color,marker=mark,ms=5.4,mec="white",mew=.5,ls=line,lw=2)
            upper.plot([v["at"]/1000 for v in series],[v["wins"]["mean"] for v in series],**style)
            lower.plot([v["train_s"] for v in series],[v["reward"]["mean"] for v in series],**style)
        upper.set(xscale="log",xticks=[25,50,100,250,500,1000],
                  xticklabels=["25","50","100","250","500","1000"],
                  yticks=[0,.25,.5,.75,1],yticklabels=["0","25","50","75","100%"])
        upper.minorticks_off()
        upper.set_xlabel("Decisions per policy (thousands, log scale)",labelpad=8)
        lower.set_xlabel("Training time for all 512 policies (s)",labelpad=8)
        lower.set_xlim(left=0)
        if not j:
            upper.set_ylabel("Mean success",color=INK,labelpad=10)
            lower.set_ylabel("Mean return",color=INK,labelpad=10)
    export(fig,where,"epochs",
           "Markers show measured checkpoints. The 100K policies match within each task. "
           "A high win rate alone does not establish return non-inferiority.",png)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("--figures",type=Path)
    p.add_argument("--png",action="store_true")
    args = p.parse_args()
    pilot = json.loads(args.pilot.read_text())
    experiment = json.loads(args.data.read_text())
    text = report(pilot,experiment)
    with args.report.open("x") as f:
        f.write(text)
    if args.figures:
        args.figures.mkdir(parents=True,exist_ok=True)
        chart(experiment,args.figures,args.png)

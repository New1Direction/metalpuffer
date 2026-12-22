"""Fixed cohorts and launch pairs for the repeated 30-second experiment."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from statistics import median

from study import ORDER, TASKS, POINTS, GAMES, GATES, design, jobs, seeds, collect, insist
from tables import LABELS, ci, num, pct, row, table

REPEATS = range(10)
ARMS = ("fixed","scheduled")
CLOCKS = ("train","verified","exit")
TIMES = (60,30,10)
RESAMPLES = 20_000


def folder(root,i):
    return root/f"group-{i:02d}"


def preflight():
    all_seeds = set()
    counts = Counter()
    first = Counter()
    for j in REPEATS:
        for t in ORDER:
            group = seeds(t,False,j)
            spec = design(t,False,j)
            insist(len(group)==512 and all_seeds.isdisjoint(group),"seeds")
            all_seeds.update(group)
            calls = list(jobs(t,False,j))
            counts.update(role for role,_,_ in calls)
            programs = [p for p in calls if p[0] in ARMS]
            first[(t,programs[0][0])] += 1
            insist(len(calls)==(516 if j==0 else 4) and len(programs)==2 and
                   spec["late"]==(3 if t==15 else 2),"study design")
            for role,arm,args in calls:
                if role in ("single","scheduled"):
                    insist(args[args.index("--epoch-schedule")+1]==f'100000={spec["late"]}',"late epochs")
                else:
                    insist("--epoch-schedule" not in args,"control changed")
    insist(all(first[t,arm]==5 for t in ORDER for arm in ARMS),"order balance")
    insist(counts==dict(single=1536,uniform=30,initial=30,fixed=30,scheduled=30),"process count")
    print("Planned",len(all_seeds),"pairs,",dict(counts))


def intervals(values,t):
    import numpy as np
    vals = np.array(values)
    rng = np.random.default_rng(14_300_001+t)
    draws = vals[rng.integers(len(values),size=(RESAMPLES,len(values)))]
    return np.quantile(np.median(draws,axis=1),[.025,.975]).tolist()


def times(group,arm):
    proc = group["arms"][arm]
    return dict(train=proc["summary"]["train_s"],verified=proc["curve"][-1]["verified_s"],
                exit=proc["exit_s"])


def audit(root):
    from analyze import check,comparison
    from learner_stats import describe
    expected = {folder(root,j) for j in REPEATS}
    insist(set(root.iterdir())==expected,"experiment folders")
    observed = defaultdict(list)
    stored = {t:defaultdict(dict) for t in ORDER}
    last = prefix = solo = games = controls = total = 0
    versions = set()
    for j in REPEATS:
        here = folder(root,j)
        insist({f.name for f in here.iterdir()}=={TASKS[t]+".jsonl.gz" for t in ORDER},"task files")
        for t in ORDER:
            one = check(here,t,False,j,stored[t])
            insist(last<one["first"]<one["last"],"time overlap",t,j)
            last = one["last"]
            versions.add((one["binary"],one["source"]))
            observed[t].append(one)
            prefix += one["prefix"]
            solo += one["solo"]
            games += one["trained_eval_games"]
            controls += one["control_games"]
            total += one["jobs"]
    insist(len(versions)==1 and total==1656 and prefix==46_080 and solo==10_752,"incomplete experiment")
    insist(games==(60*512+1536)*GAMES*len(POINTS) and controls==60*512*GAMES,"episode count")
    tasks = {}
    for t in ORDER:
        single = list(seeds(t,False,0))
        keys = [s for j in REPEATS for s in seeds(t,False,j)]
        values = stored[t]
        tests = [comparison(values,samples,t,budget,ref,14_200_001)
                 for budget in (0,1) for ref,samples in (("fixed",keys),("single",single))]
        passed = all(test["passes"] for test in tests)
        groups = observed[t]
        def metrics(arm):
            p = [values[arm][s,1_000_000] for s in keys]
            wins = [v["eval_success"] for v in p]
            reward = [v["eval_return"] for v in p]
            return dict(wins=describe(wins),returns=describe(reward),zero=wins.count(0.),
                        reached=sum(z>=GATES[t] for z in wins))
        clocks = {a:{k:[times(r,a)[k] for r in groups] for k in CLOCKS} for a in ARMS}
        savings = [1.-x/y for x,y in zip(clocks["scheduled"]["train"],clocks["fixed"]["train"],strict=True)]
        outcomes = {k:passed and max(clocks["scheduled"][k])<30 for k in CLOCKS}
        tasks[t] = dict(groups=groups,tests=tests,metrics={a:metrics(a) for a in ARMS},clocks=clocks,
                        pass30=outcomes,gain=median(savings),interval=intervals(savings,t))
    return dict(total=total,solo=solo,games=games,controls=controls,prefix=prefix,tasks=tasks)


def report(data):
    tasks = data["tasks"]
    yes = lambda flag:"pass" if flag else "miss"
    lines = ["# Repeated 512-policy trials with fewer late PPO passes","",
             "[Design](REPEAT_PLAN.md) · [First experiment](RESULTS.md) · [Reproduction](README.md#repeated-pairs)"
             " · [Measurements](../raw/epoch-repeat)","",
             "This experiment keeps two late PPO passes on Memory and KeyCorridor. Obstructed Maze "
             "uses three because the two-pass version missed its return gate in the first experiment. "
             "The schedules change the optimization cost. They are separate from the original "
             "[fixed-workload results](../experiments/STABILITY.md).","",
             f'All {data["total"]:,} launches were checked on the same M4. Each of the 30 paired groups '
             "used fresh training seeds, one million decisions per learner, 16 environments per "
             "policy and 100 held-out games at seven checkpoints. "
             f'The {data["prefix"]:,} pre-switch checkpoint comparisons matched exactly, as did '
             f'all {data["solo"]:,} comparisons with separate one-learner runs in the first round. '
             f'Trained evaluations totaled {data["games"]:,} games. Another {data["controls"]:,} '
             "games measured uniform and initial policies. Each pair shares its evaluation keys.","",
             "## Repeated 30-second test","",
             "Each clock gets a pass only if all ten scheduled processes finish within 30 s "
             "on that clock and all four learning checks pass for the task. The median saving "
             "uses the ten paired fractional reductions in training time. Its 95% interval "
             "resamples entire process pairs. The verified clock stops at the final reported "
             "score and includes launch, setup and all evaluations.",""]
    lines += table("Task|PPO passes|Learning|Training|Verified|Exit|Median saving|95% CI (%)")
    for t,d in tasks.items():
        recipe = {10:"4 → 2",5:"3 → 2",15:"4 → 3"}
        lines.append(row(LABELS[t],recipe[t],f'{sum(x["passes"] for x in d["tests"])}/4',
                         *[yes(d["pass30"][k]) for k in CLOCKS],pct(d["gain"]),ci(d["interval"],100,2)))
    lines += ["","## Complete process timings","",
              "All durations are seconds. Each row counts ten separate 512-learner launches.",""]
    lines += table("Task|Arm|Clock|Median|Range|Under 60|Under 30|Under 10")
    for t,d in tasks.items():
        for arm in ARMS:
            for name,v in d["clocks"][arm].items():
                lines.append(row(LABELS[t],arm,name,num(median(v),3),
                                 f"{min(v):.3f}–{max(v):.3f}",*[sum(s<lim for s in v) for lim in TIMES]))
    lines += ["","## Quality","",
              "The scheduled arm is compared to 5,120 fixed-epoch policies per task and to "
              "512 standalone scheduled policies per task. Use the same two-sided paired "
              "95% intervals, absolute success and uniform gates, minimum return ratio "
              "of 0.98 and minimum success difference of −2 percentage points. Each interval "
              "resamples whole policies. The 100K mark is part of the 1M schedule.",""]
    lines += table("Task|Checkpoint|Control|Win Δ (pp)|95% CI|Return ratio|95% CI|Absolute|Result")
    for t,d in tasks.items():
        for item in d["tests"]:
            bounds = item["intervals"]
            lines.append(row(LABELS[t],f'{item["at"]:,}',item["reference"],num(100*item["difference"],3),
                             ci(bounds["success_difference"],100,3),num(item["ratio"],4),
                             ci(bounds["return_ratio"],1,4),yes(item["absolute"]),yes(item["passes"])))
    lines += ["","## Final outcomes","",
              "Each arm has 5,120 policies. Bottom deciles use the 512 lowest values "
              "of each metric separately.",""]
    lines += table("Task|Arm|Mean wins|Bottom wins|Meet target|Zero wins|Mean return|Median|SD|Bottom return")
    for t,d in tasks.items():
        for arm,m in d["metrics"].items():
            w = m["wins"]
            lines.append(row(LABELS[t],arm,pct(w["mean"]),pct(w["worst_decile"]),m["reached"],m["zero"],
                             *[num(m["returns"][k],4) for k in ("mean","median","sd","worst_decile")]))
    lines += ["","## Every timing pair","",
              "Each link gives all training, evaluation, energy and memory records in order. "
              "F and S denote fixed and scheduled epochs. An asterisk marks a group mean "
              "below its absolute success target. The decision above uses the registered pooled "
              "comparisons and separately reports the first 512 standalone pairs.",""]
    lines += table("Group|Task|First|F train s|S train s|S M/s|S verified s|S exit s|F 100K|S 100K|F 1M|S 1M")
    for j in REPEATS:
        for t,d in tasks.items():
            group = d["groups"][j]
            name = f'[{LABELS[t]}](../raw/epoch-repeat/group-{j:02d}/{TASKS[t]}.jsonl.gz)'
            def mark(a,idx):
                p = group["arms"][a]["curve"][idx]["wins"]["mean"]
                return pct(p)+("∗" if p<GATES[t] else "")
            f,s = [times(group,a) for a in ARMS]
            lines.append(row(j,name,"S" if (ORDER.index(t)+j)%2 else "F",num(f["train"],3),num(s["train"],3),
                             num(512/s["train"]),num(s["verified"],3),num(s["exit"],3),
                             *[mark(a,k) for k in (2,-1) for a in ARMS]))
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode",required=True)
    sub.add_parser("plan")
    run = sub.add_parser("collect")
    run.add_argument("root",type=Path)
    run.add_argument("--power",action="store_true")
    check = sub.add_parser("audit")
    check.add_argument("root",type=Path)
    check.add_argument("report",type=Path)
    check.add_argument("--json",type=Path)
    args = p.parse_args()
    preflight()
    if args.mode=="collect":
        args.root.mkdir(parents=True)
        for j in REPEATS:
            collect(folder(args.root,j),False,args.power,j)
    if args.mode=="audit":
        result = audit(args.root)
        if args.json:
            with args.json.open("x") as f:
                print(json.dumps(result,allow_nan=False,sort_keys=True),file=f)
        with args.report.open("x") as f:
            f.write(report(result))
        print("PASS",result["total"],"runs,",result["prefix"],"prefix records,",result["solo"],"solo records")
        for t,d in result["tasks"].items():
            print(TASKS[t],"30s",d["pass30"])

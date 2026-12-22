#!/usr/bin/env python3
"""Generate the native quality tables from an audited report, without training."""
import argparse
import json
from pathlib import Path

LABELS = ("Empty 5","Empty 8","Empty 16","DoorKey","FourRooms","KeyCorridor","SimpleCrossing",
          "LavaGap","Dynamic Obstacles","MultiRoom","Memory","Unlock","Fetch","PutNear",
          "RedBlueDoors","Obstructed Maze")


def ci(pair,scale=1.,precision=3):
    if pair is None:
        return "inconclusive"
    a,b = pair
    return f"[{a*scale:.{precision}f}, {b*scale:.{precision}f}]"


def pct(x):
    return f"{100*x:.3f}%" if round(x,4)==1. and x<.99999999 else f"{100*x:.2f}%"


def num(x,digits=2):
    return f"{x:.{digits}f}" if x is not None else "—"


def fmt(k):
    return f"{k:,}" if k else "—"


def table(columns):
    entries = columns.split("|")
    return ["| "+" | ".join(entries)+" |","|---|"+"---:|"*(len(entries)-1)]


def row(*cols):
    return "| "+" | ".join(map(str,cols))+" |"


def label(r):
    return LABELS[r["task"]]


def checked(data):
    rows = data["results"]
    if data["stage"]!="confirm" or [r["task"] for r in rows]!=list(range(16)):
        raise ValueError("Full locked study required")
    for r in rows:
        if (r["n"]!=512 or r["divergences"] or r["comparisons"]!=3584 or r["train"]["faults"]
                or r["train"]["training_decisions"]!=512_000_000):
            raise ValueError("Incomplete evidence")
    return rows


def report(data):
    rows = checked(data)
    total = len(rows)*2
    end = sum(int(r["checkpoints"][1]["passes"]) for r in rows)
    whole = sum(int(q["passes"]) for r in rows for q in r["checkpoints"])
    short = sum(512-r["checkpoints"][1]["successes"] for r in rows)
    zero = sum(r["checkpoints"][1]["zero_win"] for r in rows)
    if whole+len(data["misses"])!=total:
        raise ValueError("Gate count mismatch")
    failures = ", ".join(f'{LABELS[r["task"]]} at {q["at"]:,}' for r in rows
                         for q in r["checkpoints"] if not q["passes"])
    lines = ["# Paired MiniGrid learning on Apple M4","",
             f"**{end}/16 tasks passed at 1M and {whole-end}/16 at 100K.** "
             "The comparison matches 512 independent one-policy processes per task against "
             "one 512-policy process. All 57,344 paired checkpoint records agreed on the "
             "recorded learning statistics, weight digest and evaluation digest. The comparison "
             "excludes physical slot and clock fields. No numerical failures were recorded.","",
             "The experiment comprises 8,192 pairs of training seeds. Every policy saw 16 "
             "training environments and 100 separate held-out games at each of seven checkpoints. "
             "The last population evaluation used 819,200 games across the 16 tasks. The 100K "
             "check is part of a 1M learning-rate schedule. "
             "Each run started with a fresh process on a previously used system.","",
             ("Missed gates include "+failures+"." if failures else
              "All pre-registered gates passed. Individual policies can still fail."),"",
             f"At 1M, {short} of 8,192 policies missed their task target, including {zero} "
             "without a single win. These policies also had the same outcome when trained alone. "
             "All policies enter the statistics.","",
             "[Plan](PLAN.md) · [Recipes](configs/confirm.json) · [Analysis](audit.py) · "
             "[Raw runs](raw/confirm) · [Per-seed records and controls](#reproduction)","",
             "![Success, returns and wall times by task](charts/quality.svg)","",
             "## Headline comparisons","",
             "Each task link opens its compressed JSON Lines evidence. Success is the mean "
             "of independent per-policy win fractions. The last two columns count individual "
             "policies meeting the task target and policies with zero wins at 1M. A task passes "
             "only when both arms reach the mean success target and beat uniform return, "
             "and both paired confidence bounds support non-inferiority.",""]
    lines += table("Task|Target|100K success|100K gate|1M success|Wins / 51,200|1M gate|Meet / 512|Zero wins")
    for r in rows:
        a,b = r["checkpoints"]
        gate = lambda q:"pass" if q["passes"] else "**miss**"
        lines.append(row(f'[{label(r)}](raw/confirm/{r["name"]}.jsonl.gz)',pct(r["gate"]),
                         pct(a["sequential_success"]),gate(a),pct(b["sequential_success"]),f'{round(b["sequential_success"]*51200):,}',gate(b),
                         b["successes"],b["zero_win"]))
    lines.extend(["","## Confidence intervals","",
                  "Each interval uses 20,000 paired bootstrap resamples of training seeds. "
                  "Columns for the absolute metrics show population means and their 95% intervals. "
                  "The last two columns compare population to standalone. Required lower bounds are "
                  "0.98 for the ratio of mean returns and −2 percentage points for the difference in "
                  "mean success. A collapsed paired interval follows from equal measurements on "
                  "the paired seeds. It does not establish equality for other engines or untested "
                  "settings. Absolute intervals quantify sampling uncertainty across learners.",""])
    for i,name in enumerate(("100K","1M")):
        lines.extend(["### "+name,""])
        lines += table("Task|Mean return|Return CI|Mean success|Success CI (%)|Return ratio CI|Success Δ CI (pp)")
        for r in rows:
            q = r["checkpoints"][i]
            c = q["ci"]
            lines.append(row(label(r),num(q["sequential_return"],4),ci(c["mean_return"]),
                             pct(q["sequential_success"]),ci(c["mean_success"],100,3),
                             ci(c["return_ratio"],1,3),ci(c["success_difference"],100,2)))
        lines.append("")
    lines.extend(["## Lower tail and controls","",
                  "The lower decile is the mean of the worst 52 policies for each metric. "
                  "Variance uses the sample denominator. The first two return columns are fixed "
                  "uniform actions and the actual initialization, both evaluated before training. "
                  "Several recipes initialize trainable channels to favor visible interactions. "
                  "Compare the initial and final scores before attributing gains to "
                  "PPO. Memory uses first-person observations, a recurrent policy and a record "
                  "of visible objects. KeyCorridor and Obstructed Maze maintain an estimate of "
                  "what the agent is carrying. See [the inputs and initialization](ARCHITECTURE.md).",""])
    lines += table("Task|Uniform|Initial|Final median|Final variance|Low 10% return|Low 10% success|Final entropy|Gradient norm")
    for r in rows:
        q = r["checkpoints"][1]
        m = q["metrics"]
        a = m["eval_return"]
        lines.append(row(label(r),num(q["uniform_return"],4),num(q["initial_return"],4),
                         num(a["median"],4),num(a["variance"],5),num(a["worst_decile"],4),
                         pct(m["eval_success"]["worst_decile"]),num(m["entropy"]["mean"],4),
                         num(m["grad_norm"]["mean"],5)))
    lines.extend(["","## Work and time","",
                  "Each row measures a single synchronized population run, including all epochs "
                  "and the last partial rollout. M/s counts training decisions once. Updates sum "
                  "optimizer steps over all policies. Compilation measures the runtime library "
                  "and pipelines. Evaluation time covers the seven checkpoints. Verified time is "
                  "from just before launch through the last reported evaluation. Exit also includes "
                  "output and teardown. The final column sums the training intervals of the 512 "
                  "one-policy processes in that row.",""])
    lines += table("Task|Updates|M/s|Per policy/s|Policies/min|Compile ms|Train s|Eval s|Verified s|Exit s|Solo sum s")
    for r in rows:
        t = r["train"]
        lines.append(row(label(r),fmt(t["optimizer_updates"]),num(t["sps"]/1e6),num(t["per_learner_sps"],0),
                         num(r["policies_per_min"],0),num(r["setup"]["compile_s"]*1e3),
                         num(t["train_s"],3),num(t["eval_s"],3),num(r["curve"][-1]["launch_to_verified_s"],3),
                         num(r["process_s"],3),num(r["single_train_total"],1)))
    lines.extend(["","## Target attainment","",
                  "The cohort target is the first scheduled observation where mean success reaches "
                  "the task gate. Policy medians instead use each learner’s first crossing. These "
                  "are discrete checkpoint times with right censoring at 1M. A dash indicates a "
                  "target or median that was never observed. A policy can later fall below the gate. "
                  "These timings are descriptive and differ from final quality.",""])
    lines += table("Task|Cohort steps|Train s|Verified s|Median policy steps|Median verified s|Censored")
    for r in rows:
        c = r["cohort_crossing"] or {}
        p = r["policy_crossing"]["population"]
        lines.append(row(label(r),fmt(c.get("steps")),num(c.get("train_s"),3),
                         num(c.get("launch_to_verified_s"),3),fmt(p["median_steps"]),
                         num(p["median_verified"],3),p["censored"]))
    lines.extend(["","![Learning curves on the step grid](charts/decisions.svg)","",
                  "![Learning curves against verified process time](charts/wall.svg)","",
                  "## Memory and power","",
                  "All sizes are decimal MB. Task physical footprint, process RSS and Metal "
                  "allocations overlap on unified memory. The per-policy estimate divides peak "
                  "footprint by 512. PSTR is the local system sensor. Energy has no idle subtraction. "
                  "The training-only figure uses synchronized training windows. Energy per solved "
                  "policy divides total launch-through-exit energy by the count of final policies "
                  "meeting the success gate, charging for failed learners too. Gaps in sensor "
                  "coverage leave an entry blank.",""])
    lines += table("Task|Planned MB|Footprint MB|RSS MB|Metal MB|MB per policy|Train W|Train J/M|Process J|J per solved")
    for r in rows:
        e = r["energy"]
        t = r["train"]
        lines.append(row(label(r),num(r["config"]["planned_bytes"]/1e6,1),num(t["peak_footprint"]/1e6,1),
                         num(t["peak_rss"]/1e6,1),num(t["peak_metal"]/1e6,1),
                         num(t["peak_footprint"]/512e6,3),num((e.get("active") or {}).get("avg_W")),
                         num(e.get("J_per_M"),3),num((e.get("process") or {}).get("J"),1),
                         num(e.get("J_per_solved_policy"),3)))
    lines.extend(["","## Reproduction","",
                  f'The study used commit `{rows[0]["commit"]}` and binary SHA-256 `{rows[0]["binary"]}`. '
                  "Use [the plan](PLAN.md) to build and run a fresh study. To check the included "
                  "evidence, run from the project root with NumPy and Matplotlib installed. "
                  "To print a specific launch command, use `python3 bench/learners/recipe.py memory` "
                  "or `python3 bench/learners/recipe.py memory --arm single --index 0`. The optional "
                  "`--strict` switch makes any missed quality gate a nonzero exit. A data error "
                  "fails the audit with either setting.","",
                  "```bash","D=$(mktemp -d)",
                  'python3 bench/learners/audit.py --json "$D/report.json"',
                  'python3 bench/learners/tables.py "$D/report.json" "$D/QUALITY.md"',
                  'python3 bench/learners/figures.py "$D/charts" --quality "$D/report.json"',
                  "```","",
                  "Every process record in the compressed files contains its command. Each "
                  "`policy` line includes the seed, evaluation aggregate, digest and optimizer "
                  "statistics. Use `--save-dir` to regenerate snapshots "
                  "from those commands. The tables include neither development seeds nor "
                  "population transfers."])
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    text = report(json.loads(args.input.read_text()))
    with args.output.open("x") as f:
        f.write(text)

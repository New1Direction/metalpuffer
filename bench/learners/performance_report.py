#!/usr/bin/env python3
"""Build the scaling tables from validated performance records."""
import argparse
import json
from statistics import median
from pathlib import Path

from campaign import TASKS, PRIMARY
from performance import COUNTS
from tables import LABELS, num, pct, fmt, row, table


def record(samples,mode="train",n=512,variant="release"):
    [r] = [r for r in samples["summary"]
           if (r["mode"],r["count"],r["variant"])==(mode,n,variant)]
    return r


def link(study,task):
    return f'[{LABELS[task]}](raw/release/{study}/{TASKS[task]}.jsonl.gz)'


def stages(data):
    names = {
        "Simulation + forward":("rollout","pose_features","project_poses","indexed_rollout"),
        "Recompute":("rescore",),
        "GAE + loss":("advantages","advantages_and_first_loss","advantages_and_loss","ppo_loss"),
        "Backward":("weight_backward","activation_backward","temporal_backward"),
        "Update":("adamw","muon"),
    }
    stages = {k:v[1] for k,v in data.items() if k!="initialize"}
    if set(stages)-{k for group in names.values() for k in group}:
        raise ValueError(stages)
    total = sum(stages.values())
    return {key:sum(stages.get(k,0) for k in parts)/total for key,parts in names.items()}


def report(items):
    releases = {r["task"]:r for r in items if r["study"]=="scale"}
    [paths] = [r for r in items if r["study"]=="paths"]
    sustained = [r for r in items if r["study"]=="sustained"]
    profiles = [r for r in items if r["study"]=="profile"]
    if set(releases)!=set(PRIMARY) or len(items)!=17:
        raise ValueError("Incomplete study")
    n = sum(r["overlaps"] for r in releases.values())
    number = sum(len(r["rows"]) for r in items)
    revisions = ", ".join(f"`{k[:12]}`" for k in sorted({r["commit"] for r in items}))
    lines = ["# Scaling independent policies on the base M4","",
             f"{number} fresh processes used the same executable. Within each task and "
             "repeat, every larger training run included all prior learner seeds. "
             f"All {n:,} overlapping policy records matched at the seven evaluation "
             "checkpoints, ignoring timestamps. The process pairs and confidence intervals "
             "that determine learning quality are in [the separate study](QUALITY.md).","",
             "[Protocol and commands](PERFORMANCE_PLAN.md) · [Raw measurements](raw/release) · "
             "[Verifier](scaling.py) · [Profiles](#isolated-kernel-time) · "
             "[First sweep and clock failure](CLOCKS.md)","",
             "The first 594-process sweep had one duration that failed a mixed-clock "
             "containment check. We kept the data and repeated the entire schedule with "
             "both clocks at the process boundary. The release chart uses that second "
             "sweep. Every policy’s recorded results matched between sweeps.","",
             "![Independent training throughput and memory](charts/scaling.svg)","",
             "## PPO throughput","",
             "Millions of actual training decisions per second. Every cell is the median "
             "of three full-budget, synchronized runs with 1M decisions per learner. "
             "The action count excludes evaluation, resets, padding and PPO sample reuse. "
             "One step means one decision applied to one game. Each column uses that task’s "
             "[registered policy and optimizer](configs/confirm.json). Read across the row "
             "as a workload comparison, since the networks, horizons and epoch counts vary.",""]
    lines += table("Policies|Active games|"+"|".join(link("scale",i) for i in PRIMARY))
    for n in COUNTS:
        lines.append(row(fmt(n),fmt(16*n),*[num(record(releases[i],n=n)["sps"]/1e6) for i in PRIMARY]))
    lines += ["","## 512 policies at 1M decisions each","",
              "There are 8,192 active environments and 512,000,000 training decisions per run. "
              "Both initialization and the seven evaluations are outside train time. Verified "
              "time includes launch, pipeline creation, setup, all training and every evaluation "
              "through the last reported score. Exit also includes teardown. The final success "
              "column reports the median of the three final win fractions. All rates below use "
              "the training clock.",""]
    lines += table("Task|Train s|Verified s|Exit s|M/s range|Per policy/s|Policies/min|Success")
    for i in PRIMARY:
        x = record(releases[i])
        lines.append(row(LABELS[i],num(x["train_s"],3),num(x["launch_to_verified_s"],3),
                         num(x["process_s"],3),num(x["min_sps"]/1e6)+"–"+num(x["max_sps"]/1e6),
                         num(x["per_learner_sps"],0),num(x["policies_per_min"],0),pct(x["success"])))
    lines += ["","### Resource use","",
              "Peak task footprint and Metal allocation are maxima over the three runs. Both "
              "measurements share unified memory. Energy per million decisions uses the "
              "training windows. Energy per solved policy charges for the whole process, "
              "including unsuccessful learners. PSTR measures the local system. Dashes show "
              "missing coverage. Compilation is the median runtime library and pipeline build "
              "on a used system with uncontrolled OS caches.",""]
    lines += table("Task|Compile ms|Ready ms|Peak MB|Metal MB|MB per learner|Train J/M|J per solved")
    for i in PRIMARY:
        r = record(releases[i])
        lines.append(row(LABELS[i],num(r["compile_s"]*1e3),num(r["ready_s"]*1e3),
                         num(r["peak"]/1e6,1),num(r["peak_metal"]/1e6,1),num(r["peak"]/512e6,3),
                         num(r.get("J_per_M"),3),num(r.get("J_per_solved"),3)))
    lines += ["","The three replicates for each count were fresh processes in a shuffled "
              "order. Their first and later durations are shown below. All use a previously "
              "used system. The OS shader cache was never cleared. The swap figures are "
              "system-wide point samples around all 99 commands in each task’s scaling sweep. "
              "They cannot attribute page-outs to a process.",""]
    lines += table("Task|First exit s|Later exit s|First compile ms|Later compile ms|Planned MB|Peak RSS MB|System swap MiB before → after")
    for i in PRIMARY:
        r = record(releases[i])
        raw = [x for x in releases[i]["rows"] if x["count"]==512 and x["mode"]=="train"]
        def used(text):
            return text.split("used = ")[1].split()[0] if "used = " in text else "—"
        lines.append(row(LABELS[i],num(r["first_process_s"],3),num(r["later_process_s"],3),
                         num(raw[0]["compile_s"]*1000),num(median(x["compile_s"] for x in raw[1:])*1000),
                         num(raw[0]["planned_bytes"]/1e6,1),num(r["peak_rss"]/1e6,1),
                         " → ".join(map(used,releases[i]["swap"]))))
    lines += ["","### Separate component rates","",
              "The environment control samples random legal actions and steps real games. "
              "The inference control repeats forward passes on fixed pre-encoded inputs, with no "
              "simulation or gradient work. Rates are in millions per second. Do not add these "
              "to training throughput. The same observation contract does not imply the same "
              "work per call across modes. For example, pose projection is training-only.",""]
    if releases[5]["binary"]=="c266edc0aae5df8573b2873938ef073690eabd2abecc4f6261e2ee1595dd41a3":
        lines += ["**Correction for this archive.** The KeyCorridor fixed-input probe left "
                  "its extra item-memory channels at zero. Treat that forward rate as "
                  "historical. Training and evaluation computed those features normally. "
                  "See the [input check and fix](experiments/SAFETY.md).",""]
    lines += table("Task|Environment decisions/s (M)|Forward samples/s (M)|PPO decisions/s (M)")
    for i in PRIMARY:
        lines.append(row(LABELS[i],*[num(record(releases[i],mode)["sps"]/1e6)
                                     for mode in ("env","inference","train")]))
    lines += ["","## 1,024 independent learners","",
              "Each process trained 1,024 policies in 16,384 concurrent worlds to 1.024 billion "
              "decisions, followed by 102,400 final evaluation episodes. Times, win rates and "
              "numbers meeting the per-task gate are medians of three launches. The memory "
              "column is the largest task footprint. These are scaling seeds. Only the "
              "512-policy study has a standalone match for every seed.",""]
    lines += table("Task|Train s|Verified s|Exit s|M/s|Peak MB|Success|Meet / 1,024")
    for i in PRIMARY:
        x = record(releases[i],n=1024)
        lines.append(row(LABELS[i],num(x["train_s"],3),num(x["launch_to_verified_s"],3),
                         num(x["process_s"],3),num(x["sps"]/1e6),num(x["peak"]/1e6,1),
                         pct(x["success"]),x["solved"]))
    lines += ["","## Empty-8x8 execution paths","",
              f"The [path experiment](raw/release/paths/empty-8x8.jsonl.gz) checked "
              f"{paths['overlaps']:,} matching per-seed checkpoint records across implementations "
              "of the same policy. H is hidden width, L counts tanh layers and E counts epochs. "
              "The one-epoch speed control has only one optimizer update per rollout, so the "
              "policy ratio is one when its loss is evaluated. The registered two-epoch training "
              "runs exercise the PPO replay path. The projection computes a separate table for "
              "every learner and weight version. Evaluation never uses that table.",""]
    lines += table("H × L|E|Precision|Execution|M/s|Train s|Verified s|Peak MB|Success")
    for variant,h,e,precision,method in [
        ("direct","16 × 1",2,16,"Direct"),("features","16 × 1",2,16,"Features"),
        ("release","16 × 1",2,16,"Projection"),("float","16 × 1",2,32,"Projection"),
        ("large-direct","64 × 2",2,16,"Direct"),("large","64 × 2",2,16,"Projection"),
        ("single-pass","16 × 1",1,16,"Projection")]:
        x = record(paths,variant=variant)
        lines.append(row(h,e,"FP"+str(precision),method,num(x["sps"]/1e6),num(x["train_s"],3),
                         num(x["launch_to_verified_s"],3),num(x["peak"]/1e6,1),pct(x["success"])))
    lines += ["","## Consecutive launches","",
              "All runs are retained. Each series uses one task, 512 independent learners and "
              "1M training decisions each. Conditioning is elapsed time before the final ten "
              "launches. Drift compares the last five with the preceding five on the training "
              "clock. Reported thermal codes are the maximum observed system state during "
              "those ten processes. Sampling alone cannot demonstrate thermal equilibrium.",""]
    lines += table("Task|Runs|Conditioning s|First 10 M/s|Last 10 M/s|Drift|Median train s|Worst train s|Verified s|Thermal code")
    for rr in sustained:
        x = record(rr)
        code = [m["sensor"].get("worst_thermal") for m in rr["rows"][-10:]]
        peak = max(code) if all(c is not None for c in code) else "—"
        lines.append(row(link("sustained",rr["task"]),x["n"],num(x["conditioning_s"]),
                         num(x["first10_sps"]/1e6),num(x["last10_sps"]/1e6),
                         pct(x["within_last10_delta"]),num(x["last10_train_s"],3),
                         num(x["last10_worst_train_s"],3),num(x["last10_verified_s"],3),peak))
    lines += ["","During the earlier execution-path comparison, system swap use rose from "
              f'{used(paths["swap"][0])} to {used(paths["swap"][1])}. During the separate sustained '
              "block, [host snapshots](raw/sustained-host.txt) show unchanged swap-out counts "
              "and zero throttled pages at both endpoints. Page-outs and swap-ins occurred. "
              "These are host counters, with other applications active.","",
              "## Isolated kernel time","",
              "Shares of profiled GPU command time, excluding initialization, at 8,192 decisions "
              "per learner. Separating commands changes scheduling, so this is a bottleneck "
              "diagnostic. For a projected network, the first column includes every weight-version "
              "projection. The recompute column is the separate replay dispatch only.",""]
    keys = None
    for rr in sorted(profiles,key=lambda k:k["task"]):
        for r in sorted(rr["rows"],key=lambda a:a["variant"]):
            values = stages(r["profile"])
            if keys is None:
                keys = list(values)
                lines += table("Task|Path|"+"|".join(keys))
            lines.append(row(link("profile",rr["task"]),r["variant"],
                             *[pct(values[k]) for k in keys]))
    lines += ["","## Audit","",
              f'Collection revisions were {revisions}. All series used engine source digest '
              f'`{items[0]["source"]}` and executable SHA-256 `{items[0]["binary"]}`. '
              "To regenerate the tables and figure from the checked-in evidence, use Python with "
              "NumPy and Matplotlib. A new experiment uses [the fixed commands](PERFORMANCE_PLAN.md).","",
              "```bash","D=$(mktemp -d)","B=bench/learners",
              'python3 "$B/scaling.py" "$B"/raw/release/*/*.jsonl.gz --json "$D/performance.json"',
              'python3 "$B/performance_report.py" "$D/performance.json" "$D/PERFORMANCE.md"',
              'python3 "$B/figures.py" "$D/charts" --scaling "$D/performance.json"',"```"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("json",type=Path)
    p.add_argument("dest",type=Path)
    args = p.parse_args()
    content = report(json.loads(args.json.read_text()))
    with args.dest.open("x") as f:
        f.write(content)

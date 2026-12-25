"""Generate the development screen and independent seed validation tables."""
import argparse
import json
from pathlib import Path
from statistics import median

from screen import BASE,GRID,N,POINTS,insist
from tables import num,pct,ci,row,table

NAMES = {"original":"Original","selected":"Selected"}


def grid_report(pilot,data):
    insist(pilot["pilot"] and pilot["matches"]==224 and not data["pilot"],"pilot")
    insist(len(data["grid"])==len(GRID)==32 and data["decisions"]==16_384_000_000,"grid")
    chosen = data["selected"]
    conclusion = ("No alternative qualified. The selection rule stops the experiment here."
                  if chosen is None else
                  f"Setting **{chosen}** qualified and ranked first for confirmation. "
                  "Only the [new training pairs](RESULTS.md) test generalization.")
    lines = ["# Independent Protein sweep on RedBlueDoors","",
             "[Frozen design](PLAN.md) · [Commands](README.md) · [Pilot](../raw/reliability/pilot.jsonl.gz)"
             " · [Sweep](../raw/reliability/screen.jsonl.gz)","",
             "Each launch trained two groups of 256 independent models concurrently on the "
             "M4. Each of the 32 settings used all 512 development seeds exactly once, "
             "giving 16,384 trained policies and 16.384 billion training decisions. "
             "There was no transfer. Each model saw 100 held-out games at each of seven marks. "
             "These evaluations were used for selection, so their outcomes are development estimates.","",
             conclusion,"",
             "## Reliability by setting","",
             "Miss counts policies winning fewer than 70 of 100 final games. Zero counts "
             "policies with no final wins. The lower decile is the mean of the 52 lowest "
             "final returns. Eligibility uses both marks, the absolute gate and the number "
             "of misses relative to the original. The procedure does not select an individual "
             "policy or use speed as a tiebreaker. See [selection](PLAN.md#development-and-selection).",""]
    lines += table("ID|Width|LR|Entropy|100K wins|100K return|1M wins|1M return|Low decile|Miss|Zero|Status")
    for r in data["grid"]:
        i = r["id"]
        a,b = r["early"],r["final"]
        state = "original" if i==BASE else ("**selected**" if i==chosen else
                ("eligible" if r["eligible"] else "excluded"))
        lines.append(row(i,r["width"],num(r["lr"],3),num(r["entropy"]),pct(a["success"]),
                         num(a["reward"],4),pct(b["success"]),num(b["reward"],4),
                         num(b["bottom"],4),b["miss"],b["zero"],state))
    times = data["seconds"]
    lines += ["","## Validation and timing","",
              "In a separate full-budget pilot, 32 one-learner processes tested one policy "
              "from each setting. All 224 matched the mixed sweep on the recorded weight "
              "and evaluation digests, gradient norm, entropy, episode count, updates and "
              "scores. The first analysis failed because it assumed one-based rounds. "
              "The native JSON uses rounds 0 through 6. We fixed the index check in "
              "[the audit](screen.py) and validated the same pilot archive. No policy was retrained.","",
              f"Training the mixed population of {N} took a median of {median(times):.3f} s "
              f"(range {min(times):.3f}–{max(times):.3f} s) across 32 processes. "
              "All 32 settings share that clock. It does not identify a per-configuration "
              "training rate. Each trial still received one million decisions.","",
              "## Pilot scores","",
              "The pilot used 16 new seeds per setting. Individual rows use different seeds. "
              "These results have no bearing on the choice of setting.",""]
    lines += table("Setting|100K wins|1M wins|1M return|Miss|Zero")
    for r in pilot["grid"]:
        b = r["final"]
        lines.append(row(r["id"],pct(r["early"]["success"]),pct(b["success"]),
                         num(b["reward"],4),b["miss"],b["zero"]))
    return "\n".join(lines)+"\n"


def confirmation(data):
    selected = data["selection"]
    total = data["totals"]
    insist(total["matched"]==7168 and total["jobs"]==1084 and len(data["groups"])==10,"counts")
    q = sum(r["passes"] for r in data["comparisons"])
    old,new = [p for p in data["outcomes"] if p["at"]==POINTS[-1]]
    direction = "passed" if data["improved"] else "did not pass"
    lines = ["# RedBlueDoors reliability on fresh seed pairs","",
             "[Protocol](PLAN.md) · [Development screen](SCREEN.md) · [Frozen choice](../raw/reliability/choice.json)"
             " · [All runs](../raw/reliability/confirmation) · [Reproduce](README.md)","",
             f'**{new["miss"]:,} selected policies missed the target, compared to {old["miss"]:,} '
             f'original policies in 5,120 fresh pairs.** The preset reliability test {direction}, '
             f'with {q}/6 quality comparisons passing. Each policy received one million training '
             "decisions and 100 independent evaluation games at each of seven marks.","",
             "A miss is a policy winning fewer than 70 of its final 100 games. To pass we require "
             "the upper 95% bound on the change in miss fraction to fall below zero and all six "
             "paired quality comparisons to pass. The effect is specific to these two recipes and "
             "this task. This experiment does not replace the [first learning study](../QUALITY.md) "
             "or [sustained timing runs](../experiments/STABILITY.md).","",
             "## What changed","",
             "The original and the selected recipe share a one-layer tanh network with visible "
             "object features, trainable interaction initialization, two PPO epochs per rollout, "
             "16 environments, 64 decisions per lane, FP16 matrix inputs and FP32 accumulation. "
             "The same seed defines both runs in each pair. Each comparison with a "
             "standalone run keeps the same shape and initial weights. The audit also "
             "requires paired initial weight digests to agree whenever the selected and "
             "original recipes share the same width.",""]
    lines += table("Recipe|Width|Learning rate|Entropy coefficient")
    for r,label in NAMES.items():
        option = selected[r]
        lines.append(row(label,option["width"],num(option["lr"],3),num(option["entropy"])))
    lines += ["","## Failures at 1M","",
              "Differences are selected minus original, in percentage points. Intervals resample "
              "complete policy pairs 20,000 times. Each endpoint uses all training seeds.",""]
    lines += table("Endpoint|Original count|Selected count|Original rate|Selected rate|Change (pp)|95% CI (pp)")
    for i,(label,k) in enumerate((("Below 70 wins","miss"),("No wins","zero"))):
        lines.append(row(label,old[k],new[k],pct(old[k]/5120),pct(new[k]/5120),
                         num(data["delta"][i]*100,3),ci([z[i] for z in data["limits"]],100,3)))
    lines += ["",f'There were {data["saved"]} pairs where only the selected recipe met the target '
              f'and {data["lost"]} where only the original did. '
              f'The {total["jobs"]:,} processes included {total["decisions"]:,} training decisions '
              f'and {total["episodes"]:,} evaluation games. All {total["matched"]:,} '
              "scheduled checkpoints of the standalone controls matched their batched counterparts "
              "on every recorded learning field.","","## Distribution over 5,120 policies per arm","",
              "Each bottom decile contains 512 policies ranked by the respective outcome.",""]
    lines += table("Recipe|Steps|Mean wins|Median wins|Bottom wins|Mean return|Median|SD|Bottom return|Miss|Zero")
    for t in data["outcomes"]:
        w,v = t["win_stats"],t["return_stats"]
        lines.append(row(NAMES[t["setting"]],f'{t["at"]:,}',*[pct(w[k]) for k in ("mean","median","worst_decile")],
                         *[num(v[k],4) for k in ("mean","median","sd","worst_decile")],t["miss"],t["zero"]))
    lines += ["","## Paired quality tests","",
              "Both arms must reach 70% mean success and beat uniform on mean return. "
              "Lower 95% bounds must reach −2 percentage points for win rate and 0.98 "
              "for the ratio of mean returns. Intervals are per comparison.",""]
    lines += table("Comparison|Checkpoint|Pairs|Win Δ (pp)|95% CI|Return ratio|95% CI|Absolute|Result")
    for c in data["comparisons"]:
        ok = lambda b:"pass" if b else "miss"
        bounds = c["ci"]
        lines.append(row(c["test"],f'{c["t"]:,}',c["n"],num(100*c["difference"],3),
                         ci(bounds["success_difference"],100,3),num(c["ratio"],4),ci(bounds["return_ratio"],1,4),
                         ok(c["absolute"]),ok(c["passes"])))
    lines += ["","## Time on the M4","",
              f'Median paired reduction in training time was {pct(data["gain"])} '
              f'(95% interval {ci(data["gain_ci"],100,2)}%, resampling ten complete process pairs). '
              "An increase above 2% is flagged as a cost. Verified includes launch, training and "
              "all evaluations through the final score. Each row below uses all 512 policies.",""]
    if data["gain"]<-.02:
        lines += ["**Cost flagged.** The selected recipe took more than 2% longer by the paired median.",""]
    lines += table("Group|Recipe|Setup ms|Train s|Million/s|Verified s|Exit s|Win rate|At goal|Return|Peak MB")
    for g in data["groups"]:
        b = g["block"]
        for r in list(NAMES)[::(-1 if b%2 else 1)]:
            a = g["arms"][r]
            s = a["summary"]
            lines.append(row(f'[{b}](../raw/reliability/confirmation/block-{b:02d}.jsonl.gz)',
                             NAMES[r],num(a["setup"]["ready_s"]*1e3,1),num(s["train_s"],3),
                             num(s["sps"]/1e6),num(a["verified_s"],3),num(a["exit_s"],3),
                             pct(s["success"]),N-a["miss"],num(s["mean_return"],4),num(s["peak_footprint"]/1e6,1)))
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--grid",type=Path,nargs=2,metavar=("PILOT","STUDY"))
    mode.add_argument("--confirmation",type=Path)
    args = parser.parse_args()
    if args.grid:
        text = grid_report(*(json.loads(f.read_text()) for f in args.grid))
    else:
        text = confirmation(json.loads(args.confirmation.read_text()))
    with args.output.open("x") as f:
        f.write(text)

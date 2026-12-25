"""Separate the interaction weight prior from its implicit action biases."""
import argparse
import json
from pathlib import Path
from collect import HERE, POINTS, collect, group, key, insist

TASK = 15
MASKS = (1,3)


def population(folder,mask):
    from ablations.audit import read,stable
    f = folder/(key(TASK,mask)+".jsonl.gz")
    record, = (r for r in read(f) if r.get("arm")=="population")
    initial = [r for r in record["rows"] if r["type"]=="initial"]
    policies = [stable(r) for r in record["rows"] if r["type"]=="policy"]
    return initial,policies


def verify_default(original,pilot):
    expected = len(group(TASK,pilot))
    for m in MASKS:
        a,x = population(original,m)
        b,y = population(original,m+4)
        insist(len(a)==expected and a==b and x==y and len(x)==expected*len(POINTS),
               "different starting models or training records",m)
    return len(MASKS)*expected*len(POINTS)


def audit(folder,original,pilot):
    from ablations.audit import BUDGETS, check_one, contrast
    repeats = verify_default(original,pilot)
    insist({f.name for f in folder.iterdir()}=={key(TASK,m)+".jsonl.gz" for m in MASKS},"wrong archive")
    controls = {}
    last = 0
    for m in (1,3,5,7):
        controls[m] = check_one(original,TASK,m,pilot)
        last = max(last,controls[m][0]["end"])
    rows = []
    for m in MASKS:
        fixed,uniform,ref = controls[m+4]
        fresh,draws,vals = check_one(folder,TASK,m,pilot,neutral=True)
        insist(fresh["start"]>last,"overlap")
        last = fresh["end"]
        insist(fixed["config"]["action_bias"]==[0,0,-2,-2,-2,-2,-2],"reference bias")
        insist(controls[m][0]["config"]["action_bias"]==[],"implicit bias")
        insist(all(controls[k][1]==draws==uniform for k in controls),"uniform labels")
        for k in ("binary","source","n","n_solo","jobs","comparisons","games","training"):
            insist(fresh[k]==fixed[k],"arm mismatch",k)
        a,_ = population(original,m+4)
        b,_ = population(folder,m)
        insist(len(a)==len(b)==fresh["n"] and all(
               x["hyper"]==y["hyper"] and x["weight_digest"]!=y["weight_digest"]
               for x,y in zip(a,b,strict=True)),"ineffective override")
        checks = [contrast(vals[at],ref[at],TASK,at) for at in BUDGETS]
        rows.append(dict(mask=m,checks=checks,neutral=fresh,original=fixed))
    return dict(pilot=pilot,duplicates=repeats,rows=rows)


def write_report(pilot,data):
    from tables import ci,num,pct,row,table
    from ablations.report import decision
    insist(pilot["pilot"] and not data["pilot"],"protocol")
    count = lambda key:sum(v["neutral"][key] for v in data["rows"])
    lines = ["# Explicit zero-bias controls for Obstructed Maze","",
             "[Study design](BIAS_PLAN.md) · [Original combinations](RESULTS.md) · [Reproduction](README.md#zero-bias-controls)","",
             "Omitting the command-line bias leaves the interaction initializer's own trainable "
             "biases in place. In the original study, masks 1 and 5 and masks 3 and 7 therefore "
             "repeated the same starting conditions on this task. All "
             f'{data["duplicates"]:,} paired population checkpoint records in these comparisons '
             "matched exactly after excluding clocks and physical slot. The apparent zero "
             "difference in those rows gives no evidence for the effect of removing the biases.","",
             "We added two runs of 512 policies, now setting all seven initial biases to zero "
             "while keeping the four interaction weights. All 1,024 starting digests changed. "
             "The uniform control still gave identical results on every seed. These conditions "
             "reuse the 512 original seeds, with and without the public inventory estimate. "
             f'The {count("jobs"):,} commands included {count("training"):,} training decisions, '
             f'{count("games"):,} held-out games and {count("comparisons"):,} exact checkpoint '
             "comparisons with one-learner processes.","",
             "## Paired comparisons","",
             "The control starts at 0 for the two rotation logits and −2 for the other five. "
             "The new model starts at 0 for all seven. All other options are paired within "
             "each row. Both models train all biases. The intervals resample whole learners "
             "20,000 times. See [the criteria](PLAN.md) for the two quality bounds. "
             "The last column tests the first 100 zero-bias models against their standalone "
             "counterparts, including the absolute learning gates.",""]
    lines += table("Inventory|Steps|Control win rate|Zero-bias win rate|Δ (pp)|95% CI|Return ratio|95% CI|Vs control|Vs solo")
    for r in data["rows"]:
        a,b = r["original"],r["neutral"]
        for i,(chk,solo) in enumerate(zip(r["checks"],b["solo_checks"],strict=True)):
            name = "yes" if r["mask"]==3 else "no"
            def win(x,folder):
                here = x["curve"][2 if i==0 else -1]
                v = here["metrics"]["eval_success"]["mean"]
                return f'[{pct(v)}](../raw/{folder}/{x["name"]}.jsonl.gz)'
            lines.append(row(name,f'{chk["at"]:,}',win(a,"ablation"),win(b,"bias"),
                             num(chk["difference"]*100,2),ci(chk["ci"]["success_difference"],100,2),
                             num(chk["ratio"],4),ci(chk["ci"]["return_ratio"],1,4),
                             decision(chk),decision(solo)))
    lines += ["","## Controls and pilot","",
              "The first four rows use the paired study seeds. The last two use three pilot "
              "seeds. None of the pilot outcomes selected an option. Counts include every policy.",""]
    lines += table("Group|Inventory|Initial bias|Policies|Initial wins|1M wins|No wins|1M return|Train s")
    for record in (data,pilot):
        for r in record["rows"]:
            for mode in (("neutral",) if record["pilot"] else ("original","neutral")):
                v = r[mode]
                metrics = v["curve"][-1]
                dest = "bias-pilot" if record["pilot"] else ("ablation" if mode=="original" else "bias")
                text = "Pilot" if record["pilot"] else "Study"
                lines.append(row(f'[{text}](../raw/{dest}/{v["name"]}.jsonl.gz)',
                                 "yes" if r["mask"]==3 else "no",
                                 "control" if mode=="original" else "zero",v["n"],
                                 pct(v["initial"]["eval_success"]["mean"]),
                                 pct(metrics["metrics"]["eval_success"]["mean"]),metrics["zero"],
                                 num(metrics["metrics"]["eval_return"]["mean"],4),num(v["summary"]["train_s"],3)))
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    for name in ("verify","collect","audit"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--pilot",action="store_true")
        cmd.add_argument("--original",type=Path)
        if name!="verify":
            cmd.add_argument("directory",type=Path)
        if name=="collect":
            cmd.add_argument("--power",action="store_true")
        if name=="audit":
            cmd.add_argument("result",type=Path)
    docs = sub.add_parser("report")
    docs.add_argument("pilot_json",type=Path)
    docs.add_argument("study_json",type=Path)
    docs.add_argument("output",type=Path)
    args = parser.parse_args()
    if args.mode=="report":
        with args.output.open("x") as f:
            f.write(write_report(json.loads(args.pilot_json.read_text()),json.loads(args.study_json.read_text())))
    elif args.mode=="collect":
        collect(args.directory,args.pilot,args.power,neutral=True)
    else:
        base = args.original or HERE.parent/"raw"/("ablation-pilot" if args.pilot else "ablation")
        if args.mode=="verify":
            print("Repeated records",verify_default(base,args.pilot))
        if args.mode=="audit":
            result = audit(args.directory,base,args.pilot)
            with args.result.open("x") as f:
                print(json.dumps(result,sort_keys=True,allow_nan=False),file=f)
            print("PASS both bias overrides and exact standalone checks")

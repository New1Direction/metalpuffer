"""Summarize paired optimization screens, keeping all drift and failed runs visible."""
import argparse
import json
from pathlib import Path
import shlex

import compare
from rebuild import ARCHIVES, HERE, design
from campaign import read
from tables import row, table
from validate import insist


def archive(name):
    return ARCHIVES/(name+".jsonl.gz")


def plan(name):
    return next(read(archive(name)))["spec"]


def command(name):
    s = plan(name)
    arms = " ".join(f'{k}="$D/{k}"' for k in s["variants"])
    return (f'python3 "$X/compare.py" run "$D/{name}.jsonl.gz" {arms} '
            f'--cases {shlex.join(s["cases"])} --steps {s["steps"]} '
            f'--repeats {s["repeats"]} --n {s["n"]}')


def script(names):
    required = sorted(set(k for name in names for k in plan(name)["variants"]))
    return ["D=$(mktemp -d)","X=bench/learners/experiments",
            'python3 "$X/rebuild.py" --build "$D" '+shlex.join(required),*map(command,names)]


def render():
    history = json.loads((HERE/"decisions.json").read_text())
    _,base = design()
    archives = [f.name.split(".")[0] for f in ARCHIVES.glob("*.jsonl.gz")]
    insist(sorted(history)==sorted(archives),"incomplete record of variants")
    report = ["# Implementation trials on Apple M4","",
              "[Selection rules](PLAN.md) · [Exact diffs](variants) · "
              "[Earlier experiments](../EXPERIMENTS.md)","",
              f"Every candidate derives from local revision `{base}`, recovered with [the control patch](trial-base.patch). The first row of each archive "
              "contains the source hashes, full design and executable hashes. "
              "The control and each candidate run in separate processes, alternating "
              "or rotating order within each group. The profiled first run is excluded "
              "from timing summaries and included in the identity test. The clock "
              "covers all training commands through GPU completion and all PPO passes.","",
              "Throughput columns give the median in millions of training decisions per "
              "second. Gains are medians of paired rate changes. Exit times are medians "
              "of whole-process seconds including setup and 16 evaluation games per policy. "
              "Each profile processes 8,192 decisions per policy. The drift column counts "
              "runs differing on a non-clock policy record, including weight and episode "
              "digests, relative to the matched control. A passing screen requires zero "
              "drift, at least eight timed pairs, at least 75% faster pairs and a median "
              "paired improvement greater than 3%. A passing screen is specific to that "
              "workload. Selection also considers the other tasks and code complexity.","",
              "## Trials",""]
    rows = []
    for name,description in history.items():
        spec = plan(name)
        arms = spec["variants"]
        link = name
        report += [f"### {link}","",
                   f'Control `{arms[0]}`, {spec["n"]:,} learners, {spec["steps"]:,} '
                   f'decisions per learner, {spec["repeats"]} timed repeats.',""]
        if isinstance(description,dict):
            failed = [r for r in read(archive(name)) if r.get("event")=="run" and not r["ok"]]
            insist([r["label"] for r in failed]==description["failed"] and failed,"failure log",name)
            report += [description["note"],""]
            continue
        data = compare.summary(archive(name),False)
        report += table("Task / path|Trial|Base M/s|Trial M/s|Gain|Faster|Exit base|Exit trial|Drift|Screen")
        for r in data:
            label = r["candidate"]
            text = f'[{label}](variants/{label}.diff)' if label!="ref" else "ref"
            report.append(row(r["case"],text,f'{r["baseline_mps"]:.2f}',f'{r["trial_mps"]:.2f}',
                              f'{r["median_gain"]:+.2%}',f'{r["faster"]}/{len(r["gains"])}',
                              f'{r["baseline_wall"]:.3f}',f'{r["trial_wall"]:.3f}',len(r["differences"]),
                              "pass" if r["eligible"] else "no"))
            bg,tg = r["baseline_gpu"],r["trial_gpu"]
            common = set(bg)|set(tg)
            stages = sorted(common-{"initialize","evaluate"},key=lambda k:(-abs(bg.get(k,0)-tg.get(k,0)),k))
            def top(k):
                return f'{k} {1000*bg.get(k,0):.2f} → {1000*tg.get(k,0):.2f}'
            rows.append(row(name,r["case"],label,*map(top,stages[:2])))
        report += ["",description,""]
    report += ["## Component measurements","",
               "The two largest absolute changes in isolated GPU work per case appear "
               "below, in milliseconds for the profile pass. Each entry gives control "
               "then candidate. A zero can indicate work fused into another dispatch. "
               "Use the timed pairs above to assess end-to-end training gains. "
               "Profiles serialize the commands and can change overlap and scheduling.",""]
    report += table("Trial|Task / path|Candidate|Largest difference|Second difference")+rows
    report += ["","## Reproduction","",
               "The raw trial data is omitted. The source check needs the Git history of this branch, "
               "Python 3.13 and NumPy. It recovers 88 configurations. With an external directory "
               "containing the 113 trial logs, set `MP_VARIANT_RECORDS` to that directory to "
               "verify every manifest and run `python3 bench/learners/experiments/report.py --check`.","",
               "```bash","X=bench/learners/experiments",'python3 "$X/rebuild.py"',"```","",
               "For new trials, build the control and candidates in a fresh directory. "
               "Use an otherwise idle M4. Run each command separately. A deliberate "
               "reproduction of a rejected trial can exit with an error. No trial writes "
               "over earlier evidence.","","```bash",*script(list(history)),"```",""]
    return "\n".join(report)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    dest = p.add_mutually_exclusive_group(required=True)
    dest.add_argument("--check",action="store_true")
    dest.add_argument("--output",type=Path,help="New report file")
    args = p.parse_args()
    if not ARCHIVES.is_dir():
        p.error("provide MP_VARIANT_RECORDS with the trial logs, which are omitted here")
    path = HERE/"RESULTS.md"
    document = render()
    if args.check:
        insist(path.read_text()==document,"different report")
        print("PASS all development trial tables")
    else:
        with args.output.open("x") as f:
            f.write(document)

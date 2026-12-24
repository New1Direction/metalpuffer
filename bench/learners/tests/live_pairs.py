"""Live panel cost on the six primary workloads, Memory and Obstructed Maze."""
import argparse
import json
from pathlib import Path
import random
from statistics import median
import sys

B = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(B))
from campaign import PRIMARY, TASKS, metadata, emit, output, read, run
from quality import GAMES, N, FILE, POINTS, MARKS, flags
from scaling import fingerprint
from tables import LABELS, row, table, num
from validate import insist, validate


def schedule():
    tasks = [*PRIMARY,10,15]
    random.Random(11600801).shuffle(tasks)
    recipes = json.loads(FILE.read_text())
    for i,t in enumerate(tasks):
        for live in (i%2,1-i%2):
            cmd = flags(recipes,t,11_600_001+t*1000,N)+MARKS
            if live:
                cmd += ["--dashboard","--dashboard-learner",511]
            yield t,live,cmd


def collect(file):
    with output(file) as f:
        emit(f,metadata())
        for j,(task,live,cmd) in enumerate(schedule()):
            r = run(f,f"panel-{task}-{live}",cmd,extra=dict(task=task,arm="population",sequence=j),
                    timeout=360,dual_clock=True)
            insist(r["ok"],"failed launch retained",task,live)
        emit(f,metadata())


def audit(file):
    events = iter(read(file))
    first = next(events)
    results = {}
    fingerprints = {}
    last = 0
    for j,(t,live,cmd) in enumerate(schedule()):
        r = next(events)
        insist(r["label"]==f"panel-{t}-{live}" and last<r["launch_ns"]<r["exit_ns"],"ordering")
        last = r["exit_ns"]
        g,models,points = validate(r,t,j,("population",cmd))
        s = g["summary"][0]
        record = dict(train_s=s["train_s"],exit_s=r["process_s"],footprint=s["peak_footprint"])
        insist(N==512 and len(models)==512 and GAMES==100 and len(points)==512*len(POINTS),"count")
        signature = models,{k:fingerprint(v) for k,v in points.items()}
        insist(fingerprints.setdefault(t,signature)==signature,"panel perturbed training",t)
        insist(len(g["dashboard"])==live,"unexpected panel")
        if live:
            view, = g["dashboard"]
            insist(view["live"] and view["frames"]>=2 and view["sampled_points"]>=2 and
                   view["replay_checks"]==512,"replay",t)
            record.update(view)
        results.setdefault(t,{})[live] = record
    end = next(events)
    insist(first["event"]==end["event"]=="machine" and next(events,None) is None,"record count")
    insist(all(first[k]==end[k] for k in ("binary","sources","cpu","system")),"build")
    return results


def report(results):
    text = ["# Rendering during training","",
            "Each row compares two fresh processes with 512 learners on the same "
            "8,192 initial game streams. The runs used the "
            "[registered recipes](configs/confirm.json), one million decisions per learner, "
            "seven evaluation points, and 100 evaluation episodes per checkpoint per learner. "
            "The live arm opens the AppKit panel at learner 511 and closes automatically. "
            "The launch order alternates by pair. A single pair per task measures a "
            "particular session. Use the [repeated DoorKey experiment](DASHBOARD.md#measured-cost) "
            "for a second, shorter workload.","",
            f"Across {len(results)*N:,} paired models the initialization, evaluation digests, "
            f"weight digests and learning statistics matched at all {len(results)*N*len(POINTS):,} "
            "checkpoints. Every final lane-zero replay reached the same native state.","",
            "Times are seconds. Footprint is peak physical process memory. The "
            "training clock includes live rendering during rollouts. The process clock "
            "also includes setup, evaluation, the final frame, replay checks and teardown. "
            "A positive change means that rendering took longer.",""]
    text += table("Task|Train off|Train live|Change|Exit off|Exit live|Change|Frames|Off MB|Live MB")
    changes = []
    for t,arms in sorted(results.items()):
        a,b = arms[0],arms[1]
        d = [b[k]/a[k]-1 for k in ("train_s","exit_s")]
        changes.append(d)
        text.append(row(LABELS[t],num(a["train_s"],3),num(b["train_s"],3),f"{d[0]:+.2%}",
                        num(a["exit_s"],3),num(b["exit_s"],3),f"{d[1]:+.2%}",b["frames"],
                        num(a["footprint"]/1.e6,1),num(b["footprint"]/1.e6,1)))
    train,wall = [median(v) for v in zip(*changes)]
    text += ["",f"Median paired change over the eight tasks was {train:+.2%} for "
             f"training and {wall:+.2%} for process time.","",
             "## Reproduction","",
             "Use the repository build with an active macOS desktop. The second "
             "command checks the archived records without opening any windows.","",
             "```bash","D=$(mktemp -d)","B=bench/learners",
             'python3 "$B/tests/live_pairs.py" "$D/fresh.jsonl.gz" "$D/fresh.md" --run',
             'python3 "$B/tests/live_pairs.py" "$B/raw/live-pairs.jsonl.gz" "$D/report.md"',
             'cmp "$D/report.md" "$B/LIVE.md"',"```","",
             "[Raw launch logs](raw/live-pairs.jsonl.gz) · [Dashboard controls](DASHBOARD.md)",""]
    return "\n".join(text)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("--run",action="store_true")
    opt = p.parse_args()
    if opt.run:
        collect(opt.file)
    result = report(audit(opt.file))
    with opt.report.open("x") as f:
        f.write(result)
    print("PASS all eight paired dashboard workloads")

"""Exercise the three end-user invocations and an extra grouped search.

These are usage checks at the actual budgets. They deliberately retain
default hyperparameters, independently of the preregistered recipes.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import zlib

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from campaign import emit, metadata, output, read, run
from validate import insist

CASES = {
    "dashboard": "--env minigrid-doorkey-8x8 --learners 512 --envs-per-learner 16 "
                 "--steps-per-learner 1000000 --arch mlp --hidden 64 --fp16 --dashboard",
    "memory": "--env minigrid-memory --learners 128 --envs-per-learner 16 "
              "--arch mingru --steps-per-learner 1000000",
    "search": "--env minigrid-fourrooms --learners 256 --parallel-sweep --steps-per-learner 1000000",
    "groups": "--env minigrid-fourrooms --learners 256 --parallel-sweep --steps-per-learner 1000000 "
              "--fp16 --sweep-widths 16,32 --sweep-depths 1,2 --sweep-horizons 32,64 "
              "--sweep-minibatches 1,2 --sweep-optimizers adamw,muon",
}


def audit(r):
    name = r["label"]
    args = CASES[name].split()
    n = int(args[args.index("--learners")+1])
    insist(r["cmd"] == ["./metalpuffer",*args,"--jsonl","-"], name,"command")
    insist(r["ok"] and r["rc"] == 0, name, r.get("stderr"),r.get("failure"))
    def get(k):
        return [row for row in r["rows"] if row["type"]==k]
    cfg = get("config")
    last, = get("summary")
    insist(len(cfg)==(16 if name=="groups" else 1),name,"shapes")
    insist(all(c["envs"]==16 and c["epochs"]==2 and c["steps"]==1_000_000 and
               c["episodes"]==100 and c["mode"]=="train" for c in cfg), name,"config")
    insist(sum(c["learners"] for c in cfg)==n,name,"cohort")
    insist(last["training_decisions"] == n*1_000_000 and last["evaluation_decisions"]>=n*100 and
           math.isclose(last["sps"]*last["train_s"],n*1_000_000), name,"decisions")
    uptime = (r["uptime_exit_ns"]-r["uptime_launch_ns"])*1.e-9
    insist(r["uptime_clock"]=="mach_absolute_time()" and 0<last["train_s"]<=last["wall_s"]<=uptime,
           name,"clock")
    insist(math.isclose((r["exit_ns"]-r["launch_ns"])*1.e-9,r["process_s"]),name,"clock order")
    insist(not get("lineage") and not get("failure") and last["faults"]==0,name,"independence")
    search = "--parallel-sweep" in args
    learners = get("trial" if search else "policy")
    insist(len(learners)==n and len({p.get("hyper",p)["seed"] for p in learners})==n,name,"seeds")
    insist(len({p["weight_digest"] for p in learners})==n,name,"weights")
    insist(all(p["steps"]==1_000_000 and p["updates"]>0 for p in learners),name,"training")
    insist(sum(p["updates"] for p in learners)==last["optimizer_updates"],name,"updates")
    for metric,overall in [("eval_success","success"),("eval_return","mean_return")]:
        insist(math.isclose(statistics.mean(p[metric] for p in learners),last[overall],
                            rel_tol=1.e-6,abs_tol=1.e-8), name, metric)
    if name=="dashboard":
        panel, = get("dashboard")
        insist(panel["replay_checks"]==n and panel["frames"]>0,name,"replay")
    if name=="memory":
        insist(cfg[0]["obs"]==1 and cfg[0]["arch"]=="mingru",name,"recurrent")
    if name=="groups":
        for i in range(16):
            members = [p for p in learners if p["group"]==i]
            insist(len(members)==16 and {p["hyper"]["optimizer"] for p in members}=={"adamw","muon"},
                   name,"mixed group",i)
    print(f'PASS {name} {n} learners | {last["optimizer_updates"]} updates | '
          f'{last["train_s"]:.4f}s training | {r["process_s"]:.4f}s process | '
          f'{last["sps"]/1.e6:.3f} M/s | success {last["success"]:.4%} | '
          f'return {last["mean_return"]:.5f}')


def read_prefix(file):
    # The operator ended collection mid-command. Retain the original bytes
    # and check only complete lines preceding the interruption.
    stream = zlib.decompressobj(31)
    body = stream.decompress(file.read_bytes())+stream.flush()
    insist(not stream.eof and body.endswith(b"\n"), "unexpected interruption boundary")
    host,completed = map(json.loads,body.splitlines())
    insist(host["event"]=="machine" and host["commit"]=="773668b897571f86175e9bb3ace1ce3193fbb4e5"
           and completed["label"]=="dashboard","wrong demonstration")
    print("INTERRUPTED during Memory. First completed example only.")
    audit(completed)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("evidence",type=Path)
    cli.add_argument("--run",action="store_true",help="Launch the trainers and save to a new file")
    cli.add_argument("--cases",choices=CASES,nargs="+",default=list(CASES))
    cli.add_argument("--prefix",type=Path,help="Also read the interrupted demonstration")
    a = cli.parse_args()
    if a.prefix:
        read_prefix(a.prefix)
    if a.run:
        with output(a.evidence) as f:
            emit(f,metadata())
            for k in a.cases:
                run(f,k,CASES[k].split(),timeout=1800,dual_clock=True)
            emit(f,metadata())
    rows = list(read(a.evidence))
    insist(rows[0]["event"]==rows[-1]["event"]=="machine" and rows[0]["binary"]==rows[-1]["binary"],
           "missing or changed binary")
    insist([r["label"] for r in rows[1:-1]]==a.cases,"cases")
    for row in rows[1:-1]:
        audit(row)

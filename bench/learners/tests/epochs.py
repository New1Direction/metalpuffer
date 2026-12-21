"""Variable epoch schedules, exact sample counters, isolation and resume."""
import math
from pathlib import Path
import tempfile

from isolation import invoke, identity

SEEDS = [3_961_001,3_961_011,3_961_021,3_961_031]
BASE = ["--learners",4,"--envs-per-learner",7,"--hidden",16,"--layers",1,
        "--steps-per-learner",241,"--horizon",8,"--epochs",1,"--eval-episodes",8]
SCHEDULE = ["--epoch-schedule","55=3,149=2"]


def expected(marks,changes,batches=1,start=0):
    samples = updates = rounds = 0
    for end in marks:
        while start<end:
            epochs = max([(0,1)]+[item for item in changes if item[0]<=start])[1]
            n = min(56,end-start)
            samples += epochs*n
            updates += epochs*math.ceil(n/(56//batches))
            rounds += 1
            start += n
        yield rounds,updates,samples


def stable(rows):
    return {(p["seed"],p["steps"]):{k:v for k,v in p.items() if k not in
            ("train_s","evaluation_s","learner")} for p in rows if p["type"]=="policy"}


def check(root,options,batches):
    args = BASE+options+["--minibatches",batches]
    def train(name,marks,extra=(),keys=SEEDS,schedule=SCHEDULE):
        flags = [*args,"--seeds",",".join(map(str,keys)),"--eval-at",",".join(map(str,marks)),
                 *schedule,"--save-dir",root/name,*extra]
        rows = invoke(flags)
        return rows,identity(rows,keys,root/name)
    marks = [47,111,203,241]
    rows,ckpt = train("whole",marks)
    assert rows[0]["epoch_schedule"]==[[55,3],[149,2]]
    assert rows[-1]["training_decisions"]==241*4
    got = stable(rows)
    assert len(got)==len(SEEDS)*len(marks)
    for at,(steps,updates,samples) in zip(marks,expected(marks,[(55,3),(149,2)],batches),strict=True):
        for seed in SEEDS:
            p = got[seed,at]
            assert (p["rollouts"],p["updates"])==(steps,updates)
    assert rows[-1]["optimizer_updates"]==4*updates
    assert rows[-1]["gradient_samples"]==4*samples
    plain,_ = train("plain",marks,schedule=[])
    after,_ = train("initial",marks,schedule=["--epoch-schedule","55=1,149=1"])
    assert stable(plain)==stable(after)
    for seed in SEEDS:
        assert stable(plain)[seed,47]==got[seed,47]
        assert stable(plain)[seed,241]["updates"]<got[seed,241]["updates"]
    permuted,reverse = train("reversed",marks,["--sequential"],SEEDS[::-1])
    assert stable(permuted)==got and reverse==ckpt
    part,_ = train("part",marks[:2],["--stop-at",111])
    resumed,end = train("resume",marks[2:],["--resume-dir",root/"part"])
    assert stable(part+resumed)==got and end==ckpt
    for field in ["optimizer_updates","gradient_samples","training_decisions"]:
        assert part[-1][field]+resumed[-1][field]==rows[-1][field]
    for other in [[],["--epoch-schedule","55=3,150=2"]]:
        msg = invoke([*args,"--seed",SEEDS[0],"--resume-dir",root/"part",*other],2)
        assert "Checkpoint" in msg
    ev = invoke([*args,"--seeds",",".join(map(str,SEEDS)),"--mode","eval",
                 "--resume-dir",root/"whole",*SCHEDULE])
    assert ev[-1]["gradient_samples"]==ev[-1]["optimizer_updates"]==0
    for seed in SEEDS:
        assert stable(ev)[seed,241]["eval_digest"]==got[seed,241]["eval_digest"]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        for i,(flags,b) in enumerate([("--env minigrid-empty-8x8 --fp16",1),
                                      ("--env minigrid-memory --arch mingru --history --fp16",2),
                                      ("--env minigrid-keycorridor --encoder objects --item-memory --refresh-gae",1)]):
            check(Path(tmp)/str(i),flags.split(),b)
    grid = ["--env","minigrid-fourrooms",*BASE]
    for spec in ["55",",","=3","55=","0=1","55=0","55=33","55=2,54=1","241=2","70=1,70=3"]:
        assert invoke([*grid,"--epoch-schedule",spec,"--dry-run"],2)
    assert "Duplicate" in invoke([*grid,*SCHEDULE,*SCHEDULE,"--dry-run"],2)
    trials = invoke([*grid,"--parallel-sweep",*SCHEDULE,"--sweep-widths","16,32"])
    steps,updates,samples = next(expected([241],[(55,3),(149,2)]))
    assert trials[-1]["training_decisions"]==4*241
    assert trials[-1]["gradient_samples"]==4*samples and trials[-1]["optimizer_updates"]==4*updates
    print("PASS scheduled epoch counts, 3 exact checkpoint groups, isolation, late replay, search and invalid schedules")


if __name__=="__main__":
    main()

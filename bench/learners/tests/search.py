"""Audit the grouped Protein search against actual standalone learners."""
import json
import tempfile
from pathlib import Path

from isolation import invoke

ARGS = ["--env","minigrid-empty-5x5","--steps-per-learner",1665,"--horizon",16,
        "--hidden",16,"--layers",1,"--epochs",2,"--fp16","--eval-episodes",5]
SLOTS = ["--parallel-sweep","--learners",8,"--sweep-widths","16,32",
         "--sweep-optimizers","adamw,muon"]
FIELDS = "seed optimizer decay normalize lr entropy clip gamma gae_lambda vf max_norm weight_decay beta1 beta2 epsilon momentum".split()


def subset(rows, kind):
    return [r for r in rows if r["type"] == kind]


def replay(tmp, trials, flags):
    for r in trials:
        hp = r["hyper"]
        hp_file = tmp/"hypers.csv"
        hp_file.write_text(",".join(str(int(hp[k])) if isinstance(hp[k],bool) else str(hp[k]) for k in FIELDS))
        solo = invoke([*ARGS,"--hidden",16*(r["group"]+1),"--hyper-file",hp_file,*flags])
        p = subset(solo,"policy")[-1]
        for k in "steps weight_digest eval_digest eval_return eval_success entropy grad_norm updates".split():
            assert r[k] == p[k], (k,r,p)


def check(tmp):
    rows = invoke([*ARGS,*SLOTS])
    trials = subset(rows,"trial")
    assert len(trials) == 8 and len(subset(rows,"config")) == 2
    assert len({t["hyper"]["lr"] for t in trials}) == len(trials)
    assert rows[-1]["training_decisions"] == 8*1665 and rows[-1]["optimizer_updates"] == 8*14
    replay(tmp,trials,[])
    saved = tmp/"survivors"
    halves = invoke([*ARGS,*SLOTS,"--strategy","halving","--rounds",3,"--save-dir",saved])
    rank = subset(halves,"ranking")
    assert [x["active"] for x in rank] == [8,4,2]
    assert [x["steps"] for x in rank] == [416,832,1665]
    assert halves[-1]["training_decisions"] == 416*8+416*4+833*2
    survivors = subset(halves,"trial")[-2:]
    assert {p.name for p in saved.iterdir()} == {f'seed-{t["hyper"]["seed"]}.ckpt' for t in survivors}
    replay(tmp,survivors,["--eval-at","416,832"])
    evo = invoke([*ARGS,*SLOTS,"--strategy","evolution","--rounds",2])
    assert evo[-1]["training_decisions"] == 1665*8*2
    assert len({t["hyper"]["seed"] for t in subset(evo,"trial")}) == 16
    lineage = subset(evo,"lineage")
    assert len(lineage) == 8 and not any(e["weights_transferred"] for e in lineage)
    replay(tmp,subset(evo,"trial")[-8:],[])
    pbt = invoke([*ARGS,*SLOTS,"--strategy","pbt","--rounds",2])
    assert pbt[-1]["training_decisions"] == 1665*8
    lineage = subset(pbt,"lineage")
    assert len(lineage) == 2 and all(e["weights_transferred"] for e in lineage)
    changed = {x["seed"] for x in lineage}
    reference = invoke([*ARGS,*SLOTS,"--eval-at","832"])
    def heads(rs):
        return {t["hyper"]["seed"]:t["weight_digest"] for t in subset(rs,"trial") if t["round"] == 1}
    a,b = heads(pbt),heads(reference)
    assert {k for k in a if a[k] != b[k]} == changed
    grid = invoke([*ARGS,"--learners",8,"--parallel-sweep","--sweep-depths","1,2",
                   "--sweep-horizons","8,16","--sweep-minibatches","1,2"])
    assert len(subset(grid,"config")) == len(subset(grid,"trial")) == 8
    for extra in [["--strategy","pbt"],[*SLOTS,"--sweep-widths","16,32"],
                  [*SLOTS,"--sweep-minibatches",3],[*SLOTS,"--strategy","halving","--rounds",16],
                  [*SLOTS,"--eval-episodes",0],[*SLOTS,"--strategy","pbt","--sweep-depths","1,2,3"]]:
        invoke([*ARGS,*extra],2)
    print(json.dumps(dict(passed=True,groups=8,standalone_matches=18,halving=[8,4,2],
                          pbt_changed=sorted(changed),evolved_new_seeds=8)))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        check(Path(temp))

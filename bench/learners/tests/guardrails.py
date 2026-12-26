"""Test schedule limits, fresh state and very wide native tensor addressing."""
import argparse
from pathlib import Path
import json
import subprocess
import tempfile

from isolation import ROOT, invoke, identity


def plan(flags):
    cmd = ["./metalpuffer",*map(str,flags),"--dry-run","--jsonl","-"]
    text = subprocess.check_output(cmd,cwd=ROOT,text=True,timeout=10)
    return json.loads(text)


def quotas():
    limit = 2**23-1
    base = ["--env","minigrid-empty-8x8","--learners",3,"--envs-per-learner",16,
            "--steps-per-learner",16*limit]
    assert plan(base)["steps"]==16*limit
    for extra in [["--eval-at",1],["--steps-per-learner",16*limit+1],
                  ["--steps-per-learner",2**31-1],
                  ["--parallel-sweep","--strategy","pbt","--rounds",2],
                  ["--parallel-sweep","--strategy","halving","--rounds",2]]:
        err = invoke([*base,*extra,"--dry-run"],2)
        assert "lane" in err,err
    for mode in ["eval","inference","env"]:
        err = invoke([*base,"--mode",mode,"--save-dir","invalid","--dry-run"],2)
        assert "checkpoint" in err,err
    # The original budget fits, but stopping after one decision rounds
    # up the total number of rows. Persisted counters must be included.
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)/"early"
        args = [*base,"--eval-episodes",0]
        invoke([*args,"--stop-at",1,"--save-dir",folder])
        assert "lane" in invoke([*args,"--resume-dir",folder],2)
    print("PASS lane budgets, 32-bit bounds and checkpoint modes")


def population():
    """Refuse a run that is too large before any training, and say what would fit."""
    base = ["--env","minigrid-doorkey-8x8","--envs-per-learner",16,"--steps-per-learner",1024,
            "--hidden",32,"--layers",1,"--fp16","--encoder","objects","--horizon",64]
    assert plan([*base,"--learners",10_000])["planned_bytes"]<7_500_000_000
    for extra in ([],["--dry-run"]):
        assert "Train 1..16384 learners" in invoke([*base,"--learners",16_385,*extra],2)
        err = invoke([*base,"--learners",16_384,*extra],2)
        assert "working-set" in err,err
        fits = int(err.split("At most ")[1].split()[0])
        assert plan([*base,"--learners",fits])["learners"]==fits
        assert "working-set" in invoke([*base,"--learners",fits+1,"--dry-run"],2)
    print("PASS population and memory limits")


def fingerprint(rows):
    return {r["seed"]:{k:r[k] for k in ("eval_digest","weight_digest","grad_norm","updates",
                                          "entropy","train_return","train_episodes")}
            for r in rows if r["type"]=="policy"}


def large(work):
    # Touch the last slice with a short partial rollout. The virtual tensor
    # exceeds 2^31 half elements, but only a small fraction of it is needed.
    base = ["--env","minigrid-multiroom","--envs-per-learner",256,
            "--steps-per-learner",257,"--horizon",512,"--obs","rgb",
            "--fp16","--hidden",16,"--layers",1,"--eval-episodes",2]
    seeds = list(range(2_994_201,2_994_211))
    population = [*base,"--learners",len(seeds),"--seed",seeds[0]]
    info = plan(population)
    size = info["memory"]["x"]
    final = (size//(len(seeds)*2))*(len(seeds)-1)
    assert 2**31<final and info["planned_bytes"]<7_500_000_000
    full = invoke([*population,"--save-dir",work/"full"])
    single = invoke([*base,"--learners",1,"--seed",seeds[-1],"--save-dir",work/"solo"])
    a = identity(full,seeds,work/"full")
    b = identity(single,[seeds[-1]],work/"solo")
    assert a[seeds[-1]]==b[seeds[-1]]
    assert fingerprint(full)[seeds[-1]]==fingerprint(single)[seeds[-1]]
    result = full[-1]
    assert result["training_decisions"]==len(seeds)*257 and result["optimizer_updates"]==20
    print(json.dumps(dict(case="wide-rgb",element_offset=final,activation_bytes=size,
                          planned=info["planned_bytes"],peak_footprint=result["peak_footprint"],
                          last_seed=seeds[-1],comparison=b[seeds[-1]]),sort_keys=True))


def tape():
    """Record evaluation actions past byte 2^31. The last learners must match a run of their own."""
    base = ["--env","minigrid-empty-16x16","--mode","eval","--random-policy","--eval-episodes",256,
            "--hidden",16,"--layers",1,"--trace-eval"]
    first,learners,wide = 2_996_001,8_300,8_192
    assert wide*plan([*base,"--learners",1])["memory"]["eval_actions"]>=2**31
    tail = first+wide
    cmd = ["./metalpuffer",*map(str,[*base,"--learners",learners,"--seed",first,"--jsonl","-"])]
    kept = []
    with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE) as proc:
        for line in proc.stdout:
            if line.endswith(b'"type":"game"}\n') and int(line.split(b'"seed":')[1].split(b",")[0])>=tail:
                kept.append(json.loads(line))
    assert proc.returncode==0
    alone = invoke([*base,"--learners",learners-wide,"--seed",tail])
    assert kept==[r for r in alone if r["type"]=="game"]
    assert len(kept)==(learners-wide)*256
    print(json.dumps(dict(case="wide-tape",games=len(kept),first_byte=wide*256*1024),sort_keys=True))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--large",action="store_true",help="requires an MTLBuffer of over 5 GB")
    args = parser.parse_args()
    if args.large:
        with tempfile.TemporaryDirectory() as d:
            large(Path(d))
        tape()
    else:
        quotas()
        population()

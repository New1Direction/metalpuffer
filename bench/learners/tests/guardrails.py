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


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--large",action="store_true",help="requires an MTLBuffer of over 5 GB")
    args = parser.parse_args()
    if args.large:
        with tempfile.TemporaryDirectory() as d:
            large(Path(d))
    else:
        quotas()

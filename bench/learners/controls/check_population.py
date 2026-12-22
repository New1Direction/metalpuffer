"""Recompute paired quality decisions from the published episode data."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from population_report import BUDGETS, PRIMARY, index
from learner_stats import describe, paired
from quality import GATES
from validate import insist

ROOT = Path(__file__).resolve().parents[1] / "raw" / "population"


def compare(x,y,before,task,budget,*,seed=None):
    if seed is None:
        seed = 8_701_001+10*task+(BUDGETS.index(budget) if budget in BUDGETS else 2)
    base = before["uniform"][:,0].mean()
    gate = GATES[task]
    quality = bool(min(x[:,1].mean(),y[:,1].mean())>=gate and min(x[:,0].mean(),y[:,0].mean())>base)
    def direction(a,b):
        matrix = np.column_stack([a,b,before["uniform"][:,0],before["initial"][:,0]])
        ci = paired(matrix,seed)
        ratio = ci["return_ratio"]
        result = "inconclusive"
        if not quality:
            result = "absolute miss"
        elif ratio is not None and ratio[0]>=.98 and ci["success_difference"][0]>=-.02:
            result = "pass"
        return dict(intervals=ci,result=result,
                    ratio=float(a[:,0].mean()/b[:,0].mean()) if b[:,0].mean()>0 else None,
                    difference=float((a[:,1]-b[:,1]).mean()))
    return dict(bootstrap_seed=seed,absolute=quality,goal=gate,
                metal=direction(x,y),matched=direction(y,x))


def stats(x):
    return dict(reward=describe(x[:,0]),wins=describe(x[:,1]),zero=int((x[:,1]==0).sum()),
                perfect=int((x[:,1]==1).sum()))


def scores(data, first_seed, prefix=""):
    insist(np.array_equal(data["seeds"], np.arange(first_seed, first_seed + 512)), "seed order")
    reward = data[prefix + "reward"]
    steps = data[prefix + "steps"]
    flags = data[prefix + "flags"]
    insist(reward.shape == steps.shape == flags.shape == (512, 100), "episode grid")
    insist(np.isfinite(reward).all() and np.abs(reward).max() <= 1, "reward")
    insist((steps > 0).all() and np.isin(flags, [1, 2, 3]).all(), "episode boundaries")
    return np.column_stack([reward.mean(axis=1, dtype=float), (reward > 0).mean(axis=1)])


def main():
    audit = json.loads((ROOT / "audit.json").read_text())
    records, pairs = index(audit)
    schedule = json.loads((ROOT / "plan.json").read_text())["schedule"]
    insist(len(schedule) == 24, "schedule")
    starts, trained = {}, {}
    for job in schedule:
        task, budget, engine = job["task"], job["budget"], job["engine"]
        key = task, budget, engine
        name = job["label"]
        r = records[key]
        first = 8_500_001 + 10_000 * task
        insist(job["seed"] == first and name == r["label"], "schedule", name)
        log = ROOT / (name + ".jsonl.gz")
        insist(hashlib.sha256(log.read_bytes()).hexdigest() == r["jobs_sha256"], "log", name)
        with gzip.open(log) as f:
            launch, power = map(json.loads, f)
        insist(launch["ok"] and launch["rc"] == 0 and launch["job"] == job, "launch", name)
        insist(power["event"] == "power" and launch["archive_sha256"] == r["archive_sha256"], "source", name)
        insist(launch["process_s"] == r["launch_to_exit_s"] and
               launch["through_score_s"] == r["through_score_s"], "clocks", name)
        if task not in starts:
            with np.load(ROOT / f"initial-{task}.npz", allow_pickle=False) as data:
                starts[task] = {k: scores(data, first, k + "_") for k in ("initial", "uniform")}
            for k, x in starts[task].items():
                insist(stats(x) == audit["initial"][str(task)][k], "control", task, k)
        with np.load(ROOT / (name + ".npz"), allow_pickle=False) as data:
            x = scores(data, first)
        insist(stats(x) == r["outcomes"] and int((x[:, 1] >= GATES[task]).sum()) == r["solved"],
               "outcomes", name)
        trained[key] = x
    for task in PRIMARY:
        for budget in BUDGETS:
            result = compare(trained[task, budget, "metal"], trained[task, budget, "matched"],
                             starts[task], task, budget)
            insist(dict(task=task, budget=budget, **result) == pairs[task, budget], "intervals", task, budget)
    print("PASS 24 launches, 1,843,200 episodes and 12 paired comparisons")


if __name__ == "__main__":
    main()

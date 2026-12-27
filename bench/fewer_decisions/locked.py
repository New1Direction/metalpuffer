#!/usr/bin/env python3
"""Repeat the fixed FourRooms comparison once on a new, claimed block. See REPLICATION.md.

    python bench/fewer_decisions/locked.py rehearse
    python bench/fewer_decisions/locked.py register --first FIRST
    python bench/fewer_decisions/locked.py run --first FIRST
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from recipe_search import HERE, PUBLISHED, machine, runs, shared

ROOT = HERE.parents[1]
for folder in ("reference", "tests", "."):
    sys.path.insert(0, str(ROOT/"bench/learners"/folder))
import confirm
import seeds
import ten_thousand
from independence import distinct

POLICIES = 10_000
REHEARSAL = ("fewer-locked-rehearsal", 991_300_001, 64)
RECIPE = dict(lr=0.0282003, entropy=0.0230978, clip=0.190455, gamma=0.965014, lam=0.966504, vf=0.339144, norm=1.41538,
              beta1=0.8, beta2=0.995)
ARMS = {"control": (1_000_000, PUBLISHED), "shorter": (400_000, RECIPE)}
FLAGS = dict(lr="--lr", entropy="--entropy", clip="--clip", gamma="--gamma", lam="--gae-lambda", vf="--value-coef",
             norm="--max-grad-norm", beta1="--beta1", beta2="--beta2")
FREE_DISK = 2_500_000_000
LOCKED = [
    "metalpuffer", "bench/fewer_decisions/PLAN.md", "bench/fewer_decisions/REPLICATION.md",
    "bench/fewer_decisions/locked.py", "bench/fewer_decisions/recipe_search.py",
    "bench/substrate/SHORTER.md", "bench/substrate/confirm.py", "bench/substrate/runs.py",
    "bench/substrate/seeds.py", "bench/substrate/machine.py", "bench/substrate/reserved.json",
    "bench/learners/ten_thousand.py", "bench/learners/tests/trace_eval.py", "bench/learners/tests/independence.py",
    "bench/learners/reference/differential.py", "bench/learners/reference/replay.dylib",
    "bench/learners/memwatch.py", "bench/substrate/ledger.py",
]


def arguments(arm, first, policies):
    steps, chosen = ARMS[arm]
    settings = [part for key, flag in FLAGS.items() for part in (flag, chosen[key])]
    return ["--env", "minigrid-fourrooms", "--learners", policies, "--seed", first, "--envs-per-learner", 16,
            "--steps-per-learner", steps, "--fp16", "--minibatches", 1, "--eval-episodes", 100, "--encoder", "relative", "--arch", "mlp",
            "--obs", "full", "--hidden", 32, "--layers", 1, "--epochs", 2, "--horizon", 64, "--zero-value-head", *settings]


def train(ledger, study, arm, first, policies, weights=None):
    steps = ARMS[arm][0]
    extra = ["--save-dir", weights] if weights else []
    done = runs.launch(ledger, study, arm, ["./metalpuffer", *arguments(arm, first, policies), "--eval-at", steps, *extra,
                                            "--jsonl", "-"], HERE/"runs", timeout=900)
    if not done["ok"]:
        raise RuntimeError(f"{arm}: {done['reason']}")
    found, reported, total = [], 0, {}
    for r in ten_thousand.records(Path(done["output"])):
        if r["type"] == "policy" and r["steps"] == steps:
            found.append(dict(arm=arm, seed=r["seed"], wins=round(100*r["eval_success"]), mean_return=r["eval_return"], decisions=steps,
                              updates=r["updates"], weights=r["weight_digest"], games=r["eval_digest"]))
        elif r["type"] == "interval":
            reported = r["reported_ns"]
        elif r["type"] == "summary":
            total = r
    found.sort(key=lambda p: p["seed"])
    if total.get("faults") != 0 or [p["seed"] for p in found] != list(range(first, first+policies)):
        raise RuntimeError(f"{arm}: incomplete or faulty run")
    wins = [p["wins"] for p in found]
    return found, dict(launch=done["launch"], won_percent=sum(wins)/len(wins), policies_at_95=confirm.strict(found), lowest_wins=min(wins),
                       under_50=sum(w < 50 for w in wins), mean_return=sum(p["mean_return"] for p in found)/len(found),
                       train_s=total["train_s"], launch_to_last_score_s=(reported-done["launch_ns"])*1e-9,
                       million_decisions_per_s=total["sps"]/1e6, peak_footprint=total["peak_footprint"], memory=done["memory"])


def replay_recipe(options, seed, count):
    return arguments("shorter", seed, count)


def study(ledger, name, first, policies):
    output = HERE/"runs"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix="study-") as work:
        weights = Path(work)/"weights"
        before = machine.state()
        shorter, shorter_row = train(ledger, name, "shorter", first, policies, weights)
        control, control_row = train(ledger, name, "control", first, policies)
        after = machine.state()
        owned = distinct(weights, [p["seed"] for p in shorter], ARMS["shorter"][0])
        options = SimpleNamespace(task="fourrooms", learners=policies, jobs=8)
        check = ten_thousand.separate_check(options, weights, shorter, replay_recipe)
    problems, ranges = confirm.judge(control, shorter, check["confirmed"])
    path = (output/f"{name}-{shorter_row['launch']}.csv.gz" if policies < POLICIES
            else HERE/"results"/f"{name}.csv.gz")
    confirm.write_policies(path, (control, shorter))
    return dict(study=name, first_seed=first, passed=not problems, problems=problems, ranges=ranges,
                control=control_row, shorter=shorter_row, distinct=owned, farama=check, before=before, after=after,
                quiet=before["quiet"] and after["quiet"], policies_sha256=runs.sha256(path))


def hashes():
    shaders = sorted((ROOT/"shaders"/"learners").glob("*.metal"))
    return {str(p.relative_to(ROOT)): runs.sha256(p) for p in [*(ROOT/n for n in LOCKED), *shaders]}


def title(first):
    return f"fourrooms-400k-vs-1m-{first}"


def available(entries, first):
    name = title(first)
    if seeds.archived(first, POLICIES) or any((HERE/"results"/f"{name}.{ext}").exists() for ext in ("csv.gz", "json")):
        raise SystemExit("this block is archived, choose fresh seeds")
    if not any(c["first"] == first and c["count"] == POLICIES for c in seeds.claims(entries)):
        raise SystemExit("claim exactly 10,000 fresh seeds first")
    if any(e["kind"] in ("attempt", "launch", "result") and e["data"].get("study") == name for e in entries):
        raise SystemExit("already started, a new attempt needs new seeds")


def register(ledger, first):
    def once(entries):
        available(entries, first)
        if any(e["kind"] == "plan" and e["data"]["study"] == title(first) for e in entries):
            raise SystemExit("this study is already registered")

    once(ledger.entries())
    plan = dict(study=title(first), first_seed=first, policies=POLICIES, files=hashes())
    return ledger.append("plan", plan, check=once)


def start(ledger, first):
    def ready(entries):
        available(entries, first)
        plans = [e["data"] for e in entries if e["kind"] == "plan" and e["data"]["study"] == title(first)]
        if len(plans) != 1:
            raise SystemExit("register the comparison first")
        if plans[0]["files"] != hashes():
            raise SystemExit("the build or plan changed after registration")

    return ledger.append("attempt", dict(study=title(first), first_seed=first), check=ready)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("rehearse", "register", "run"))
    p.add_argument("--first", type=int)
    args = p.parse_args()
    if (args.first is None) != (args.action == "rehearse"):
        p.error("register and run require --first, rehearse uses only its own practice seeds")
    if not __debug__:
        p.error("run without -O so checkpoint assertions are enabled")
    ledger = shared()
    if args.action == "register":
        entry = register(ledger, args.first)
        print(f"REGISTERED: ledger entry {entry['seq']}")
        return
    import numpy  # fail before training if an analysis dependency is missing
    ten_thousand.farama()
    if shutil.disk_usage(ROOT).free < FREE_DISK:
        sys.exit("Free at least 2.5 GB of disk space first.")
    with machine.exclusive():
        if args.action == "run":
            start(ledger, args.first)
            name, first, policies = title(args.first), args.first, POLICIES
        else:
            name, first, policies = REHEARSAL
        try:
            result = study(ledger, name, first, policies)
        except Exception as problem:
            result = dict(study=name, first_seed=first, passed=False,
                          problems=[runs.private(f"{type(problem).__name__}: {problem}")])
        if args.action == "run":
            ledger.append("result", result)
            with (HERE/"results"/f"{name}.json").open("x") as f:
                json.dump(result, f, indent=1, allow_nan=False)
                f.write("\n")
    print(json.dumps(result, indent=1))
    print(f"{'PASS' if result['passed'] else 'FAIL'}: {'; '.join(result['problems'])}")
    sys.exit(not result["passed"])


if __name__ == "__main__":
    main()

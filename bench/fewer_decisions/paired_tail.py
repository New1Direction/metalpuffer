#!/usr/bin/env python3
"""Register and run one paired FourRooms comparison. See TAIL.md."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from types import SimpleNamespace

import locked
import repaired
from locked import HERE, ROOT, confirm, machine, runs, seeds, shared, ten_thousand
from independence import Checkpoint, path as checkpoint_path

BATCH = 2500
ARMS = {"stock": 1_000_000, "fixed": 400_000}
PHASES = {"development": 10_000, "final": 20_000}


def require(test, why):
    if not test:
        raise ValueError(why)


def arguments(arm, first, n):
    if arm == "stock":
        return locked.arguments("control", first, n)
    require(arm == "fixed", "unknown arm")
    return repaired.arguments(first, n)


def environment():
    differential, _ = ten_thousand.farama()
    upstream = Path(differential.minigrid.__file__).resolve().parents[1]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream, text=True).strip()
    require(revision == "08893dfd47d358fe3395bd4fd3009bb40694828f", "wrong Farama checkout")
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=upstream), "edited Farama checkout")
    packages = {k: importlib.metadata.version(k) for k in ("gymnasium", "numpy", "pygame-ce")}
    require(packages == {"gymnasium": "1.4.0", "numpy": "2.5.5", "pygame-ce": "2.5.8"}, "wrong replay environment")
    return {"farama": revision, **packages}


def plan(phase, first):
    study = f"fourrooms-tail-{phase}-{first}"
    claim = HERE / f"tail-{phase}.json"
    spec = json.loads(claim.read_text())
    require((spec["first"], spec["pairs"], spec["phase"]) == (first, PHASES[phase], phase), "wrong declaration")
    files = [claim, HERE / "TAIL.md", HERE / "repaired.py", Path(__file__).resolve()]
    hashes = {str(p.relative_to(ROOT)): runs.sha256(p) for p in files}
    return dict(study=study, phase=phase, first=first, pairs=PHASES[phase], batch=BATCH, rules=spec,
                files=locked.hashes() | hashes, environment=environment(),
                commands={a: arguments(a, first, BATCH) for a in ARMS})


def development_eligible(result, rule):
    """The candidate must work. A low stock minimum alone cannot disqualify it from testing."""
    if result["passed"]:
        return True
    if rule != "candidate" or result.get("problems") != ["stock had a policy below 90"]:
        return False
    n = PHASES["development"]
    stock, fixed = (result["stats"][a] for a in ARMS)
    complete = all(s["policies"] == n and s["verified_games"] == 100*n and
                   n - s["under95"] >= confirm.STRICT_SHARE*n for s in (stock, fixed))
    return (complete and fixed["minimum"] >= 90 and not fixed["under90"]
            and fixed["under95"] <= stock["under95"]
            and result["ranges"]["return_ratio"][0] >= confirm.RETURN_RATIO
            and result["ranges"]["win_points"][0] >= confirm.WIN_LOSS)


def unchanged_runner(revision, expected):
    """Only the registration check changed between development and confirmation."""
    file = Path(__file__).resolve()
    old = subprocess.check_output(["git", "show", f"{revision}:{file.relative_to(ROOT)}"], cwd=ROOT)
    require(hashlib.sha256(old).hexdigest() == expected, "development source mismatch")
    current = file.read_bytes()
    require(old.split(b"def guard(", 1)[0] == current.split(b"def development_eligible(", 1)[0] and
            old.split(b"\ndef train(", 1)[1] == current.split(b"\ndef train(", 1)[1], "changed execution or verdict")


def guard(entries, info, start):
    blocks = seeds.claims(entries)
    a, n = info["first"], info["pairs"]
    require(any(b["first"] == a and b["count"] == n for b in blocks), "claim exactly this seed block first")
    require(not seeds.archived(a, n), "archived seeds")
    history = [e for e in entries if e["data"].get("study") == info["study"]]
    require(not any(e["kind"] in ("attempt", "launch", "result") for e in history), "attempt already consumed")
    prior = [e["data"] for e in history if e["kind"] == "plan"]
    require(prior == ([info] if start else []), "missing, duplicate or changed plan")
    if info["phase"] == "final":
        # The development addendum affects eligibility only. Keep both arms and the final judge frozen.
        dev = info["rules"]["development_study"]
        registered = [e["data"] for e in entries if e["kind"] == "plan" and e["data"].get("study") == dev]
        results = [e["data"] for e in entries if e["kind"] == "result" and e["data"].get("study") == dev]
        rule = info["rules"].get("development_gate")
        require(len(results) == len(registered) == 1 and development_eligible(results[0], rule),
                "no passing development candidate")
        old = registered[0]
        require(old["phase"] == "development" and old["environment"] == info["environment"], "development mismatch")
        require(old["first"]+old["pairs"] <= a or a+n <= old["first"], "overlapping development and final seeds")
        files = dict(old["files"])
        if rule == "candidate":
            unchanged_runner(info["rules"]["development_commit"], files.pop("bench/fewer_decisions/paired_tail.py"))
        require(all(info["files"].get(k) == v for k, v in files.items() if not k.endswith("tail-development.json")),
                "changed program since development")


def train(ledger, study, folder, arm, first, n, weights):
    steps = ARMS[arm]
    cmd = ["./metalpuffer", *arguments(arm, first, n), "--eval-at", steps,
           "--save-dir", weights, "--jsonl", "-"]
    result = runs.launch(ledger, study, arm, cmd, folder, timeout=900)
    require(result["ok"], result["reason"])
    rows, totals = [], []
    for p in ten_thousand.records(Path(result["output"])):
        if p["type"] == "summary":
            totals.append(p)
        if p["type"] != "policy":
            continue
        require(p["faults"] == 0 and p["steps"] == steps and p["eval_episodes"] == 100, "invalid policy")
        require(p["updates"] == 2*((steps+1023)//1024), "wrong update count")
        wins = round(100*p["eval_success"])
        require(0 <= wins <= 100 and abs(100*p["eval_success"]-wins) < 1e-6, "invalid win fraction")
        require(math.isfinite(p["eval_return"]), "nonfinite return")
        rows.append(dict(arm=arm, seed=p["seed"], wins=wins, mean_return=p["eval_return"], decisions=steps,
                         updates=p["updates"], weights=p["weight_digest"], games=p["eval_digest"],
                         eval_steps=p["eval_steps"]))
    rows.sort(key=lambda r: r["seed"])
    require([r["seed"] for r in rows] == list(range(first, first+n)), "missing or repeated policy")
    require(len(totals) == 1 and totals[0]["training_decisions"] == steps*n and not totals[0]["faults"],
            "missing summary, incorrect decision budget or fault")
    require(totals[0]["evaluation_decisions"] == sum(r["eval_steps"] for r in rows), "invalid game length")
    return rows, result["launch"]


def event(folder, **fields):
    with (folder / "events.jsonl").open("a") as f:
        print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), **fields)), file=f, flush=True)
        os.fsync(f.fileno())


class Ownership:
    def __init__(self):
        self.weights, self.optimizers, self.streams = set(), set(), set()

    def add(self, folder, rows):
        for row in rows:
            c = Checkpoint(checkpoint_path(folder, row["seed"]))
            require(sum(c.draws()) == row["decisions"], "wrong number of training draws")
            self.weights.add(hashlib.sha256(c.weights()).digest())
            self.optimizers.add(hashlib.sha256(c.optimizer()).digest())
            self.streams.update(state[2:] for state in c.level_streams())

    def counts(self, n):
        require(len(self.weights) == len(self.optimizers) == n and len(self.streams) == n*16, "shared policy state")
        return dict(weights=n, optimizers=n, level_streams=n*16)


def save_tapes(file, options, weights, chunk, recipe):
    """Preserve every replay input, including the actions, outside the source tree."""
    with gzip.open(file, "xb", compresslevel=1) as stream:
        batches = ten_thousand.recorded_games(options, weights, chunk, recipe)
        for policy, (task, seed, digest, games) in zip(chunk, batches, strict=True):
            require(seed == policy["seed"] and len(games) == 100, "incomplete or out-of-order replay")
            reward = math.fsum(g["reward"] for g in games)/len(games)
            require(math.isclose(reward, policy["mean_return"], abs_tol=1e-6), "different mean reward")
            # Replay consumes these actions in game order. The Farama check
            # verifies the first terminal step, end state, reward and digest.
            stream.write(json.dumps([seed, digest, games], separators=(",", ":")).encode()+b"\n")
            yield task, seed, digest, games


def replay(pool, folder, arm, weights, policies):
    options = SimpleNamespace(task="fourrooms")

    def recipe(_, first, n):
        return arguments(arm, first, n)

    batch = ten_thousand.REPLAY_BATCH
    by_seed = {p["seed"]: p for p in policies}
    verified = set()
    for start in range(0, len(policies), batch):
        chunk = policies[start:start+batch]
        detail = dict(arm=arm, first=chunk[0]["seed"], count=len(chunk))
        event(folder, kind="replay-start", **detail)
        file = folder/f"{arm}-{chunk[0]['seed']}.games.jsonl.gz"
        games = save_tapes(file, options, weights, chunk, recipe)
        decisions = 0
        for result in pool.imap_unordered(ten_thousand.replay, games, chunksize=4):
            key = result["seed"]
            require(key in by_seed and key not in verified, f"unexpected replay {key}")
            row = by_seed[key]
            require(result.get("wins") == row["wins"] and result.get("decisions") == row["eval_steps"],
                    f"Farama mismatch {result}")
            verified.add(key)
            decisions += result["decisions"]
        require(all(p["seed"] in verified for p in chunk), "missing replay")
        event(folder, kind="replay-complete", decisions=decisions, games=100*len(chunk),
              file=file.name, sha256=runs.sha256(file), **detail)
    return len(verified)


def judge(rows, verified, n):
    problems, intervals = confirm.judge(rows["stock"], rows["fixed"], verified["fixed"])
    stats = {}
    for arm, policies in rows.items():
        wins = [p["wins"] for p in policies]
        stats[arm] = dict(policies=len(wins), minimum=min(wins), under95=sum(w < 95 for w in wins),
                          under90=sum(w < 90 for w in wins), under50=sum(w < 50 for w in wins),
                          mean_wins=sum(wins)/len(wins), mean_return=sum(p["mean_return"] for p in policies)/len(wins),
                          verified_games=100*verified[arm], replay_decisions=sum(p["eval_steps"] for p in policies))
        if min(wins) < 90:
            problems.append(f"{arm} had a policy below 90")
        if verified[arm] != n or len(wins) != n:
            problems.append(f"{arm} incomplete")
    if stats["fixed"]["under95"] > stats["stock"]["under95"]:
        problems.append("more fixed policies below 95 than stock")
    return dict(passed=not problems, problems=problems, ranges=intervals, stats=stats)


def execute(ledger, info, folder):
    n = info["pairs"]
    rows = {a: [] for a in ARMS}
    verified = dict.fromkeys(ARMS, 0)
    unique = {a: Ownership() for a in ARMS}
    before = machine.state()
    with multiprocessing.get_context("spawn").Pool(8) as pool:
        for offset in range(0, n, BATCH):
            first = info["first"] + offset
            # Fixed order, balanced across blocks. Replay never feeds training.
            order = ("stock", "fixed") if offset//BATCH % 2 == 0 else ("fixed", "stock")
            for arm in order:
                with tempfile.TemporaryDirectory(dir=folder) as temp:
                    weights = Path(temp)/"weights"
                    batch, seq = train(ledger, info["study"], folder, arm, first, BATCH, weights)
                    event(folder, kind="trained", arm=arm, first=first, count=BATCH, launch=seq)
                    unique[arm].add(weights, batch)
                    rows[arm].extend(batch)
                    verified[arm] += replay(pool, folder, arm, weights, batch)
                    print(arm, first, BATCH, "trained and replayed", flush=True)
    after = machine.state()
    ownership = {arm: checks.counts(n) for arm, checks in unique.items()}
    pairs = folder/"policies.csv.gz"
    confirm.write_policies(pairs, (rows["stock"], rows["fixed"]))
    result = judge(rows, verified, n)
    return dict(study=info["study"], **result, distinct=ownership, before=before, after=after,
                policies_sha256=runs.sha256(pairs), events_sha256=runs.sha256(folder/"events.jsonl"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    require(__debug__, "run without -O")
    info = plan(args.phase, args.first)
    ledger = shared()
    if args.action == "register":
        entry = ledger.append("plan", info, check=lambda records: guard(records, info, False))
        print(info["study"], "registered", entry["seq"], entry["hash"])
        return
    require(args.out is not None and not args.out.exists(), "pass --out with a new directory")
    folder = args.out.resolve()
    require(shutil.disk_usage(folder.parent).free >= locked.FREE_DISK, "need 2.5 GB free")
    started = time.monotonic()
    with machine.exclusive():
        ledger.append("attempt", dict(study=info["study"], first_seed=args.first, pairs=info["pairs"]),
                      check=lambda records: guard(records, info, True))
        try:
            folder.mkdir()
            (folder/"plan.json").write_text(json.dumps(info, indent=2)+"\n")
            result = execute(ledger, info, folder)
        except BaseException as error:
            problem = runs.private(f"{type(error).__name__} {error}")
            ledger.append("result", dict(study=info["study"], passed=False, problems=[problem]))
            if folder.exists():
                event(folder, kind="failure", problem=problem)
            raise
        result["wall_s"] = round(time.monotonic()-started, 1)
        (folder/"result.json").write_text(json.dumps(result, indent=2)+"\n")
        ledger.append("result", result)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

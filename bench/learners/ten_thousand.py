#!/usr/bin/env python3
"""Train 10,000 independent MiniGrid policies in one process and check each one.

    make reproduce-10k

Read bench/learners/TEN_THOUSAND.md first. It fixes the question, the seeds and
the pass rule. The separate check needs the official Farama MiniGrid, so install
that first by following bench/learners/ENVIRONMENTS.md. Nothing is downloaded.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for folder in (HERE/"reference", HERE/"tests", HERE):
    sys.path.insert(0, str(folder))
import memwatch
from campaign import TASKS, metadata
from independence import distinct
from quality import FILE, GATES, POINTS, flags

LEARNERS = 10_000
GAMES = 100
STRICT_GATE = 0.95
STRICT_SHARE = 0.99
TARGET_SECONDS = 60
QUIET_IDLE = 90
FREE_DISK = 20_000_000_000
REPLAY_BATCH = 500
# First seed and decisions per policy. Launch i starts 10,000 seeds later.
RUNS = {"fourrooms": (3_300_000_001, 1_000_000), "empty-8x8": (3_500_000_001, 500_736)}
SETUP_HELP = "Install the official Farama MiniGrid by following bench/learners/ENVIRONMENTS.md, " \
             "then set PYTHONPATH and run make reproduce-10k PYTHON=/path/to/venv/bin/python"


def recipe(options, seed, count=None):
    args = flags(json.loads(FILE.read_text()), TASKS.index(options.task), seed, count or options.learners)
    args[args.index("--steps-per-learner")+1] = options.steps
    return args


def checkpoints(steps):
    """The published evaluation points, or the end alone for a shorter budget."""
    return ",".join(map(str, POINTS if steps == POINTS[-1] else (steps,)))


def cpu_idle():
    top = subprocess.run(["top", "-l", "2", "-s", "1", "-n", "0"], capture_output=True, text=True).stdout
    found = re.findall(r"([\d.]+)% idle", top)
    return float(found[-1]) if found else 0.0


def records(path):
    with path.open() as f:
        yield from map(json.loads, f)


def run(command, log):
    """Run the trainer under the memory limits. Returns its record and an error, if any."""
    done = memwatch.watch(["./metalpuffer", *command, "--jsonl", "-"], log)
    return done, done["stopped"] or (done["error"] or "the trainer failed" if done["rc"] else None)


def untrained(options, seed, work):
    """Score the starting weights on the same final games. Returns wins by seed and an error, if any."""
    log = work/"untrained.jsonl"
    _, error = run([*recipe(options, seed), "--mode", "eval"], log)
    wins = {} if error else {r["seed"]: r["eval_success"] for r in records(log) if r["type"] == "policy"}
    log.unlink()
    return wins, error


def launch(options, index, folder):
    """Train one population. A launch that breaks is reported and never replaced."""
    seed = options.seed+index*options.learners
    where = folder/f"launch-{index+1}"
    where.mkdir()
    before, error = untrained(options, seed, where)
    row = dict(launch=index+1, first_seed=seed, ok=False, idle_before=cpu_idle(), idle_after=0.0)
    if error:
        return dict(row, error=f"scoring the untrained policies failed: {error}"), []
    weights = where/"weights"
    done, error = run([*recipe(options, seed), "--eval-at", checkpoints(options.steps),
                       "--save-dir", weights], where/"records.jsonl")
    row.update(memory=done["memory"], idle_after=cpu_idle())
    if error:
        return dict(row, error=error), []
    final, reported, last = [], 0, {}
    for r in records(where/"records.jsonl"):
        if r["type"] == "policy" and r["steps"] == options.steps:
            final.append(r)
        elif r["type"] == "interval":
            reported = r["reported_ns"]
        elif r["type"] == "summary":
            last = r
    seeds = [r["seed"] for r in final]
    if last.get("faults") != 0 or seeds != list(range(seed, seed+options.learners)):
        return dict(row, error="incomplete or faulty run"), []
    try:
        owned = distinct(weights, seeds, options.steps)
    except AssertionError as problem:
        return dict(row, error=f"two learners share state or a stream: {problem}"), []
    policies = [dict(launch=index+1, learner=r["learner"], seed=r["seed"],
                     untrained_wins=round(before[r["seed"]]*GAMES), wins=round(r["eval_success"]*GAMES),
                     mean_return=r["eval_return"], decisions=r["steps"], updates=r["updates"],
                     weights=r["weight_digest"], games=r["eval_digest"]) for r in final]
    gate = GATES[TASKS.index(options.task)]
    wins = [p["wins"] for p in policies]
    row.update(
        ok=True, policies=len(policies), distinct=owned,
        at_published_gate=sum(w >= gate*GAMES for w in wins),
        at_strict_gate=sum(w >= STRICT_GATE*GAMES for w in wins),
        lowest_wins=min(wins), won=sum(wins)/len(wins)/GAMES,
        untrained_won=sum(p["untrained_wins"] for p in policies)/len(policies)/GAMES,
        untrained_at_published_gate=sum(p["untrained_wins"] >= gate*GAMES for p in policies),
        launch_to_verified_s=(reported-done["launch_ns"])*1e-9, train_s=last["train_s"],
        launch_to_exit_s=(done["exit_ns"]-done["launch_ns"])*1e-9, training_decisions=last["training_decisions"],
        peak_footprint=last["peak_footprint"], peak_metal=last["peak_metal"])
    return row, policies


def farama():
    """The replay helpers, imported late because they need Farama and the reference build."""
    import differential
    import trace_eval
    return differential, trace_eval


def replay(job):
    """Play one policy's recorded games in Farama. Returns what Farama counted."""
    task, seed, expected, games = job
    differential, trace_eval = farama()
    if not hasattr(replay, "env"):
        replay.env = differential.setup(task)[1]
    try:
        tape = b"".join(trace_eval.verify_game(replay.env, g, seed, lane) for lane, g in enumerate(games))
        if len(games) != GAMES or trace_eval.digest(tape) != expected:
            raise AssertionError("the replayed games differ from the training run's final games")
    except AssertionError as problem:
        return dict(seed=seed, error=str(problem))
    return dict(seed=seed, wins=sum(g["result"] > 0 for g in games), decisions=sum(g["steps"] for g in games))


def recorded_games(options, weights, policies, recipe_fn=None):
    """Load the saved policies in a new process and record every action of their final games."""
    for start in range(0, len(policies), REPLAY_BATCH):
        batch = policies[start:start+REPLAY_BATCH]
        command = [*(recipe_fn or recipe)(options, batch[0]["seed"], len(batch)), "--mode", "eval", "--trace-eval",
                   "--resume-dir", weights, "--jsonl", "-"]
        with subprocess.Popen(["./metalpuffer", *map(str, command)], cwd=ROOT, text=True,
                              stdout=subprocess.PIPE) as player:
            games = []
            complete = 0
            for r in map(json.loads, player.stdout):
                if r["type"] != "game":
                    continue
                games.append(r)
                if len(games) == GAMES:
                    if complete >= len(batch):
                        raise RuntimeError("unexpected games after the last saved policy")
                    p = batch[complete]
                    complete += 1
                    yield TASKS.index(options.task), p["seed"], p["games"], games
                    games = []
        if player.returncode:
            raise RuntimeError("replaying the saved policies failed")
        if games or complete != len(batch):
            raise RuntimeError("incomplete recorded games for the saved policies")


def separate_check(options, weights, policies, recipe_fn=None):
    """Every policy counts as unverified until Farama agrees with all of its games."""
    begin = time.monotonic()
    wins = {p["seed"]: p["wins"] for p in policies}
    confirmed, decisions, problems = 0, 0, []
    with multiprocessing.get_context("spawn").Pool(options.jobs) as pool:
        for got in pool.imap_unordered(replay, recorded_games(options, weights, policies, recipe_fn), chunksize=4):
            if got.get("wins") == wins[got["seed"]]:
                confirmed += 1
                decisions += got["decisions"]
            else:
                problems.append(got)
    return dict(policies=len(policies), confirmed=confirmed, games=confirmed*GAMES, decisions=decisions,
                problems=problems[:20], seconds=round(time.monotonic()-begin))


def verdict(options, rows, check):
    """Reasons the claim fails. Time is reported, never part of this list."""
    found = [f"launch {r['launch']} failed: {r['error']}" for r in rows if not r["ok"]]
    found += [f"launch {r['launch']}: only {r['at_strict_gate']:,} policies won {STRICT_GATE:.0%} of their games"
              for r in rows if r["ok"] and r["at_strict_gate"] < STRICT_SHARE*options.learners]
    if check is None:
        found.append("the separate Farama check did not run")
    elif check["confirmed"] != options.learners:
        found.append(f"Farama confirmed {check['confirmed']:,} of {options.learners:,} policies")
    return found


def prepare(options):
    """Build everything and fail early, before any training."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        sys.exit("This needs an Apple silicon Mac and a native arm64 terminal.")
    if shutil.disk_usage(ROOT).free < FREE_DISK:
        sys.exit("Free at least 20 GB of disk space first.")
    print("Building the trainer and the checks...", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        streams = Path(folder)/"streams"
        for command in (["make", "-j4", "metalpuffer"], ["bash", "bench/learners/reference/build.sh"],
                        ["clang++", "-O2", "-std=c++20", "bench/learners/tests/streams.cpp", "-o", streams]):
            done = subprocess.run(list(map(str, command)), cwd=ROOT, capture_output=True, text=True)
            if done.returncode:
                sys.exit(f"{command[0]} failed.\n{done.stderr[-3000:]}")
        for i in range(options.launches):
            command = [streams, options.seed+i*options.learners, options.learners]
            done = subprocess.run(list(map(str, command)), capture_output=True, text=True)
            if done.returncode:
                sys.exit(f"The seeds are not independent: {done.stderr.strip()}")
    if not options.skip_farama:
        try:
            farama()
        except ImportError as problem:
            sys.exit(f"Farama MiniGrid is missing ({problem}). {SETUP_HELP}")


def show(row):
    if not row["ok"]:
        print(f"  launch {row['launch']}  FAILED  {row['error']}", flush=True)
        return
    print(f"  launch {row['launch']}  {row['at_strict_gate']:,} of {row['policies']:,} policies won at least "
          f"{STRICT_GATE:.0%} of 100 games, lowest {row['lowest_wins']}%  "
          f"{row['launch_to_verified_s']:.1f} s to the last evaluation  "
          f"{row['peak_footprint']/1e9:.2f} GB peak", flush=True)
    print(f"            they won {row['won']:.2%} of their final games, against {row['untrained_won']:.2%} "
          f"of the same games before training", flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=RUNS, default="fourrooms")
    p.add_argument("--launches", type=int, default=3)
    p.add_argument("--jobs", type=int, default=max(1, multiprocessing.cpu_count()-2), help="Farama processes")
    p.add_argument("--out", type=Path, help="a new folder for the results")
    p.add_argument("--skip-farama", action="store_true", help="train only. The result then counts as unverified")
    trial = p.add_argument_group("for trying the script. Any of these makes the result unofficial")
    trial.add_argument("--learners", type=int, default=LEARNERS)
    trial.add_argument("--seed", type=int)
    trial.add_argument("--steps", type=int)
    options = p.parse_args()
    seed, steps = RUNS[options.task]
    options.official = (options.learners == LEARNERS and options.launches == 3 and not options.skip_farama and
                        options.seed is None and options.steps is None)
    options.seed = seed if options.seed is None else options.seed
    options.steps = steps if options.steps is None else options.steps
    if min(options.launches, options.learners, options.steps, options.jobs) < 1:
        p.error("--launches, --learners, --steps and --jobs must be at least 1")
    if options.learners > 16_384:
        p.error("at most 16,384 learners fit in one launch")
    if options.seed < 0 or options.seed + options.launches*options.learners > 2**32:
        p.error("all launches must fit in the unsigned 32-bit seed range")
    if not __debug__:
        p.error("run Python without -O so checkpoint checks are enabled")
    return options


def main():
    options = arguments()
    prepare(options)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = (options.out or HERE/"runs"/f"{options.task}-{stamp}").resolve()
    folder.mkdir(parents=True, exist_ok=False)
    before = metadata()
    print(f"{options.task}: {options.launches} launches of {options.learners:,} policies, "
          f"{options.steps:,} decisions each.", flush=True)
    rows, policies = [], []
    for i in range(options.launches):
        row, trained = launch(options, i, folder)
        rows.append(row)
        policies.append(trained)
        show(row)
    check = None
    if not options.skip_farama and rows[-1]["ok"]:
        print(f"Replaying the last launch in Farama: {options.learners:,} policies...", flush=True)
        check = separate_check(options, folder/f"launch-{options.launches}"/"weights", policies[-1])
        print(f"  Farama confirmed {check['confirmed']:,} of {check['policies']:,} policies over "
              f"{check['games']:,} games and {check['decisions']:,} decisions.")
    everyone = [p for group in policies for p in group]
    if everyone:
        with (folder/"policies.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, list(everyone[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(everyone)
    done = [r for r in rows if r["ok"]]
    problems = verdict(options, rows, check)
    quiet = all(min(r["idle_before"], r["idle_after"]) >= QUIET_IDLE for r in rows)
    clock = [r["launch_to_verified_s"] for r in done]
    result = dict(task=options.task, official=options.official, quiet=quiet, learners=options.learners,
                  decisions_per_policy=options.steps, launches=rows, farama=check, problems=problems,
                  launch_to_verified_s=dict(median=median(clock), worst=max(clock)) if clock else None,
                  under_target=bool(clock) and len(done) == len(rows) and max(clock) < TARGET_SECONDS)
    (folder/"result.json").write_text(json.dumps(dict(before=before, after=metadata(), result=result), indent=1)+"\n")
    if clock and options.official:
        print(f"Launch to the last evaluation: {median(clock):.1f} s median, {max(clock):.1f} s worst. "
              f"The {TARGET_SECONDS}-second target was {'met' if result['under_target'] else 'missed'}.")
    if not quiet:
        print(f"This Mac was busy (under {QUIET_IDLE}% idle), so do not publish these times.")
    if not options.official:
        print("This was a trial run, not the official one.")
    if everyone:
        print(f"One row per policy is in {folder.relative_to(ROOT) if ROOT in folder.parents else folder}/policies.csv")
    if problems:
        sys.exit(f"NOT VERIFIED: {'; '.join(problems)}.")
    print("VERIFIED.")


if __name__ == "__main__":
    main()

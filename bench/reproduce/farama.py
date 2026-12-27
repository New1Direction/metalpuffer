#!/usr/bin/env python3
"""Replay the final FourRooms games in the official Farama MiniGrid.

    python bench/reproduce/farama.py RUN_FOLDER

RUN_FOLDER comes from either FourRooms reproduction target. The saved policies play their
final games again in a new process, which records every action. Farama then
replays the actions and must agree on every step, reward and ending. Install
Farama first by following bench/learners/ENVIRONMENTS.md.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for folder in ("bench/learners/tests", "bench/learners/reference", "bench/learners"):
    sys.path.insert(0, str(ROOT / folder))
from fourrooms import GAMES, TASK, recipe
from differential import setup
from trace_eval import digest, verify_game


def replay(job):
    """Check one policy's games. Returns wins and decisions counted by Farama."""
    seed, games, expected = job
    _, env = setup(TASK)
    tape = b"".join(verify_game(env, game, seed, lane) for lane, game in enumerate(games))
    env.close()
    if digest(tape) != expected:
        raise AssertionError(f"policy {seed} played different games from the training run")
    return sum(g["result"] > 0 for g in games), sum(g["steps"] for g in games)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--jobs", type=int, default=max(1, multiprocessing.cpu_count() - 2))
    options = p.parse_args()
    record = json.loads((options.run / "result.json").read_text())
    launch = record["launches"][-1]
    policies = len(launch["wins"])
    flags, _ = recipe(record.get("benchmark", "fourrooms"), launch["seed"], policies)
    command = ["./metalpuffer", *map(str, flags), "--mode", "eval", "--trace-eval",
               "--resume-dir", str((options.run / "weights").resolve()), "--jsonl", "-"]
    done = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, check=True)
    games = [r for r in map(json.loads, done.stdout.splitlines()) if r["type"] == "game"]
    if len(games) != policies * GAMES:
        sys.exit(f"Expected {policies * GAMES:,} games and got {len(games):,}.")
    jobs = [(launch["seed"] + i, games[i * GAMES:(i + 1) * GAMES], launch["digests"][i])
            for i in range(policies)]
    with multiprocessing.Pool(options.jobs) as pool:
        counted = pool.map(replay, jobs, chunksize=8)
    wins = [w / GAMES for w, _ in counted]
    if wins != launch["wins"]:
        sys.exit("Farama counted different wins from the training run.")
    print(json.dumps(dict(policies=policies, games=len(games), decisions=sum(d for _, d in counted),
                          wins=sum(w for w, _ in counted), mismatches=0), indent=1))


if __name__ == "__main__":
    main()

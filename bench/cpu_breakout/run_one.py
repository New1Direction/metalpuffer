#!/usr/bin/env python3
"""Train one CPU-only Breakout policy, score it and keep every file.

    python3 bench/cpu_breakout/run_one.py SEED NEW_FOLDER

The clock is the one in bench/learning/run_one.py: it starts just before the trainer is launched and stops when the
scorer returns. Build first with bench/cpu_breakout/build.sh.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "trainer"), str(HERE.parent / "head_to_head")]
import check_runs
import evaluate
from common import ROOT, dump, require, sha

ROLLOUTS = 80
BATCH = 512 * 32
TRAINER_PROCESSES = 9
SCORER_PROCESSES = 10
GAMES = 1024
SCORER_SEED_OFFSET = 7_000_000
TIMEOUT_S = 120
CONFIG = ROOT / "bench/cross-platform/reference/pufferlib/config"
ROW = struct.Struct("<5i")


def command(seed: int, folder: Path) -> list[str]:
    """The settings live in trainer/check_runs.py. The trainer refuses any others."""
    return check_runs.command(HERE / "build/breakout_cpu", CONFIG, folder, seed=seed,
                              workers=TRAINER_PROCESSES, rollouts=ROLLOUTS)


def games(output: bytes, count: int) -> list[tuple[int, ...]]:
    """Rows as evaluate.py expects them: game, episode, score, frames, steps, truncated."""
    require(len(output) == count * ROW.size, "incomplete scorer output")
    return [(game, 0, score, frames, steps, cut) for game, score, frames, steps, cut in ROW.iter_unpack(output)]


def packed(spec, seed, n, hidden, layers, tmp):
    require((n, hidden, layers) == (GAMES, check_runs.HIDDEN, 1), "this scorer plays 1,024 games of one network shape")
    done = subprocess.run([HERE / "build/scorer/release", spec, str(seed), str(SCORER_PROCESSES)],
                          cwd=ROOT, stdout=subprocess.PIPE, timeout=TIMEOUT_S, check=True)
    return games(done.stdout, n)


def check_training(rows: list[dict], output: str) -> None:
    complete = len(rows) == ROLLOUTS and all(
        r["iter"] == i and r["steps"] == BATCH * i and all(math.isfinite(v) for v in r.values())
        for i, r in enumerate(rows, 1))
    require(complete and "NaNs=NO" in output, "invalid training")


def score(network: Path, seed: int, output: Path) -> dict:
    # The archived evaluator has no scorer argument. Limit the override to this call.
    original = evaluate.sharded
    try:
        evaluate.sharded = packed
        return evaluate.score(f"mpw:{network}", seed, GAMES, hidden=check_runs.HIDDEN, layers=1, output=output)
    finally:
        evaluate.sharded = original


def run(seed: int, folder: Path) -> dict:
    require(0 <= seed < 2**63 - SCORER_SEED_OFFSET, "seed out of range")
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    args = command(seed, folder)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MP_", "H2H_", "STUDY_"))}
    dump(folder / "command.json", dict(argv=args, eval_seed=seed + SCORER_SEED_OFFSET, workers=SCORER_PROCESSES))
    with (folder / "process.log").open("w") as out:
        begin = time.monotonic_ns()
        subprocess.run(args, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, check=True, timeout=TIMEOUT_S)
        exited = time.monotonic_ns()
    network = folder / "net.mpw"
    stats = score(network, seed + SCORER_SEED_OFFSET, folder / "episodes.csv.gz")
    scored = time.monotonic_ns()
    rows = [json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()]
    check_training(rows, (folder / "process.log").read_text())
    result = stats | dict(
        training_seed=seed, mpw_sha256=sha(network), steps=rows[-1]["steps"], sps=rows[-1]["sps"],
        engine_s=rows[-1]["elapsed_s"], launch_to_exit_s=(exited - begin) / 1e9,
        launch_to_score_s=(scored - begin) / 1e9)
    dump(folder / "result.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path, help="A new folder for the results.")
    a = p.parse_args()
    print(json.dumps(run(a.seed, a.out), indent=2))

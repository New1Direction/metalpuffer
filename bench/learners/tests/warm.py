#!/usr/bin/env python3
"""Preparing FourRooms levels ahead of time must not change one byte of any policy, game or score.

Each case trains twice, with prepared levels and with --no-warm-levels, and compares whole checkpoints.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isolation import ROOT, identity, invoke
from kernel_lab import fingerprint

RECIPE = ["--env", "minigrid-fourrooms", "--envs-per-learner", 16, "--hidden", 32, "--layers", 1, "--epochs", 2,
          "--horizon", 64, "--lr", 0.012, "--entropy", 0.01, "--zero-value-head", "--fp16", "--eval-episodes", 8]
SEEDS = [67, 0x80000043, 113, 775]
CASES = {
    "recipe": ["--steps-per-learner", 60_000],
    "part of a row": ["--steps-per-learner", 7_003, "--envs-per-learner", 5],
    "more games than the ring holds": ["--steps-per-learner", 65_536, "--horizon", 512],
    "recurrent": ["--steps-per-learner", 8_192, "--arch", "mingru"],
    "objects encoder": ["--steps-per-learner", 8_192, "--encoder", "objects"],
    "first person": ["--steps-per-learner", 8_192, "--obs", "first-person"],
    "one policy at a time": ["--steps-per-learner", 8_192, "--sequential"],
}


def train(folder, extra, seeds=SEEDS):
    rows = invoke([*RECIPE, *extra, "--learners", len(seeds), "--seeds", ",".join(map(str, seeds)),
                   "--save-dir", folder])
    return rows, identity(rows, seeds, folder)


def compare(root):
    for name, extra in CASES.items():
        warm, a = train(root/f"{name}-warm", extra)
        cold, b = train(root/f"{name}-cold", [*extra, "--no-warm-levels"])
        assert warm[0]["warm_levels"] and not cold[0]["warm_levels"], name
        assert a == b, name
        assert fingerprint(warm) == fingerprint(cold), name


def resume(root):
    steps = ["--steps-per-learner", 60_000]
    # The whole run also ends a rollout early at the cut, because that is part of the schedule.
    whole = train(root/"whole", [*steps, "--eval-at", 30_000])[1]
    train(root/"cut", [*steps, "--stop-at", 30_000])
    for name, flags in (("warm", []), ("cold", ["--no-warm-levels"])):
        assert whole == train(root/f"resumed-{name}", [*steps, "--resume-dir", root/"cut", *flags])[1], name


def search():
    """Evolution moves policies and seeds between slots, so a slot can hold another policy's levels."""
    args = [*RECIPE, "--steps-per-learner", 24_576, "--learners", 8, "--seed", 9000, "--parallel-sweep",
            "--strategy", "evolution", "--rounds", 3]
    # Times differ between any two runs, and the levels themselves take memory.
    keep = lambda rows: [{k: v for k, v in r.items() if not k.endswith(("_s", "_ns")) and k != "planned_bytes"}
                         for r in rows if r["type"] not in ("config", "ready", "summary", "stage", "interval")]
    a, b = keep(invoke(args)), keep(invoke([*args, "--no-warm-levels"]))
    assert a and len(a) == len(b)
    differ = [(x, y) for x, y in zip(a, b) if x != y]
    assert not differ, differ[:1]


def other_games():
    rows = invoke(["--env", "minigrid-doorkey-8x8", "--learners", 2, "--steps-per-learner", 4_096, "--hidden", 32,
                   "--layers", 1, "--fp16", "--eval-episodes", 0])
    assert not rows[0]["warm_levels"]


def generator(root):
    program = root/"warm"
    subprocess.run(["clang++", "-O2", "-std=c++20", "-Wall", "-Wextra", "bench/learners/tests/warm.cpp", "-o", program],
                   cwd=ROOT, check=True)
    print(subprocess.run([program, "1", "2000000"], check=True, capture_output=True, text=True).stdout.strip())


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        generator(root)
        compare(root)
        resume(root)
        search()
        other_games()
    print(f"PASS {len(CASES)} training shapes, resume and evolution search are byte-identical")

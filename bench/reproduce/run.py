#!/usr/bin/env python3
"""Run a training recipe on this Mac and check that the policies learned.

    make reproduce              PufferLib Breakout, 30 seeds, about two minutes
    make reproduce-cpu          The same game trained on the CPU alone, 30 seeds, about a minute
    make reproduce-fourrooms    2,048 FourRooms policies, 10 launches, about 12 minutes
    make reproduce-fourrooms-400k    Optional Forward +1.5 recipe, tuned on FourRooms

Needs an Apple silicon Mac with the Xcode Command Line Tools. Nothing is
downloaded. Results go to a new folder under bench/reproduce/runs/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import summary

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BREAKOUT_TARGET = 700
BREAKOUT_GAMES = 1024
GPU_RECIPE = dict(
    name="PufferLib Breakout",
    launch=["bench/learning/run_one.py", "--preset", "gpu-short"],
    hidden=32,
    notes=[],
    build=[
        ("the trainer", ["make", "-j4", "metalpuffer"]),
        ("the CPU scorer", ["bash", "bench/head_to_head/build_eval.sh"]),
        ("the scoring queue", ["bash", "bench/learning/build_queue.sh"]),
    ],
)
CPU_RECIPE = dict(
    name="PufferLib Breakout, trained on the CPU alone,",
    launch=["bench/cpu_breakout/run_one.py"],
    hidden=24,
    notes=["The policy reads 8 of the 118 observations. It never sees the bricks."],
    build=[("the CPU-only trainer and the scorers", ["bash", "bench/cpu_breakout/build.sh"])],
)
FOURROOMS_POLICIES = 2048
FOURROOMS_TARGET = 0.99
POLICY_TARGET = 0.95


def text(*command):
    done = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return done.stdout.strip()


def cpu_idle():
    """Percent of CPU left idle by everything on this Mac over one second."""
    found = re.findall(r"([\d.]+)% idle", text("top", "-l", "2", "-s", "1", "-n", "0"))
    return float(found[-1]) if found else None


def machine():
    """What the result depends on. No user or host names."""
    return dict(
        cpu_idle_percent=cpu_idle(),
        chip=text("sysctl", "-n", "machdep.cpu.brand_string"),
        model=text("sysctl", "-n", "hw.model"),
        memory_gb=int(text("sysctl", "-n", "hw.memsize")) // 2**30,
        macos=text("sw_vers", "-productVersion"),
        compiler=text("clang", "--version").splitlines()[0],
        commit=text("git", "rev-parse", "HEAD"),
        modified_files=len(text("git", "status", "--porcelain", "--untracked-files=no").splitlines()),
        power=text("pmset", "-g", "batt").splitlines()[0],
        thermal=text("pmset", "-g", "therm").splitlines(),
        swap=text("sysctl", "-n", "vm.swapusage"),
        memory_free=text("memory_pressure", "-Q").splitlines()[-1],
        time_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def build(steps):
    for label, command in steps:
        print(f"Building {label}...", flush=True)
        begin = time.monotonic()
        done = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if done.returncode:
            sys.exit(f"Building {label} failed.\n{done.stdout[-3000:]}")
        print(f"  done in {time.monotonic() - begin:.0f} s", flush=True)


def breakout_launch(seed, folder, recipe):
    script, *flags = recipe["launch"]
    command = [sys.executable, script, str(seed), str(folder), *flags]
    try:
        done = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=900)
    except subprocess.TimeoutExpired:
        return dict(seed=seed, ok=False, error="timeout")
    if done.returncode:
        return dict(seed=seed, ok=False, error=(done.stderr.strip().splitlines() or ["no message"])[-1])
    # A crashed writer or a malformed result must count against the block
    # without discarding later seeds or including corrupt data in the mean.
    try:
        got = json.loads((folder / "result.json").read_text())
        if got["training_seed"] != seed or got["episodes"] != BREAKOUT_GAMES:
            raise ValueError("wrong training seed or game count")
        if not 0 <= got["score"] <= 864 or not 0 <= got["truncated"] <= BREAKOUT_GAMES:
            raise ValueError("invalid score or truncation count")
        if not 0 < got["launch_to_exit_s"] <= got["launch_to_score_s"] < math.inf:
            raise ValueError("invalid launch times")
        return dict(
            seed=seed, ok=True, score=got["score"], truncated=got["truncated"],
            launch_to_exit_s=got["launch_to_exit_s"], launch_to_score_s=got["launch_to_score_s"],
            steps=got["steps"], games=got["episodes"], weights_sha256=got["mpw_sha256"],
            games_sha256=got["episode_sha256"],
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return dict(seed=seed, ok=False, error=f"invalid result ({type(exc).__name__})")


def show_breakout(row, note=""):
    if row["ok"]:
        print(f"  seed {row['seed']}  score {row['score']:6.1f}  trained {row['launch_to_exit_s']:.3f} s"
              f"  scored {row['launch_to_score_s']:.3f} s{note}", flush=True)
    else:
        print(f"  seed {row['seed']}  FAILED  {row['error']}{note}", flush=True)


def crosscheck(folder, seed, hidden):
    """Replay one policy in the original scorer, which shares no scheduling code."""
    out = folder / str(seed) / "original.csv.gz"
    done = subprocess.run([sys.executable, "bench/head_to_head/evaluate.py", "--policy",
                    f"mpw:{folder / str(seed) / 'net.mpw'}", "--hidden", str(hidden), "--layers", "1",
                    "--episodes", str(BREAKOUT_GAMES), "--seed", str(7_000_000 + seed),
                    "--crosscheck", "--out", str(out)],
                   cwd=ROOT, text=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if done.returncode:
        print(f"  original scorer, seed {seed}: {(done.stderr.strip().splitlines() or ['failed'])[-1]}")
        return False
    return out.read_bytes() == (folder / str(seed) / "episodes.csv.gz").read_bytes()


def run_breakout(folder, options, recipe=GPU_RECIPE):
    build(recipe["build"])
    before = machine()
    print(f"{recipe['name']} on {before['chip']}. {options.runs} seeds, one at a time.")
    first = breakout_launch(options.seed, folder / str(options.seed), recipe)
    show_breakout(first, "  (first launch, reported alone)")
    seeds = range(options.seed + 1, options.seed + 1 + options.runs)
    rows = []
    for seed in seeds:
        rows.append(breakout_launch(seed, folder / str(seed), recipe))
        show_breakout(rows[-1])
    result = summary.breakout(rows, BREAKOUT_TARGET)
    checked = [r["seed"] for r in rows if r["ok"]][:options.crosscheck]
    same = [crosscheck(folder, seed, recipe["hidden"]) for seed in checked]
    result = dict(result, first_launch=first, original_scorer=dict(policies=len(same), identical=sum(same)))
    print(f"\n{result['reached_target']} of {result['runs']} policies averaged at least "
          f"{BREAKOUT_TARGET} of 864 points.")
    if result["finished"]:
        a, b = result["launch_to_exit_s"], result["launch_to_score_s"]
        print(f"Mean score {result['score']['mean']:.1f}, lowest {result['score']['lowest']:.1f}.")
        print(f"Launch to trained policy {a['median']:.3f} s median, {a['worst']:.3f} s worst.")
        print(f"Launch to scored policy  {b['median']:.3f} s median, {b['worst']:.3f} s worst.")
    print(f"The original scorer gave the same games for {sum(same)} of {len(same)} policies checked.")
    for note in ["Every game starts the same way, apart from which side each new ball goes.", *recipe["notes"]]:
        print(note)
    return before, rows, result


def run_cpu_breakout(folder, options):
    return run_breakout(folder, options, CPU_RECIPE)


def fourrooms_launch(seed, save, benchmark="fourrooms"):
    # Keep a bad launch in the block and continue with the next group of seeds.
    try:
        return _fourrooms_launch(seed, save, benchmark)
    except subprocess.TimeoutExpired:
        return dict(seed=seed, ok=False, error="timeout")
    except (OSError, KeyError, IndexError, TypeError, ValueError) as exc:
        return dict(seed=seed, ok=False, error=f"invalid result ({type(exc).__name__})")


def _fourrooms_launch(seed, save, benchmark):
    from fourrooms import GAMES, recipe
    flags, marks = recipe(benchmark, seed, FOURROOMS_POLICIES)
    budget = flags[flags.index("--steps-per-learner") + 1]
    # The same policies before any training, played over the same games.
    before = subprocess.run(["./metalpuffer", *map(str, flags), "--mode", "eval", "--jsonl", "-"],
                            cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800)
    if before.returncode:
        return dict(seed=seed, ok=False, error="scoring the untrained policies failed")
    baseline = json.loads(before.stdout.splitlines()[-1])
    untrained = baseline["success"]
    if baseline["type"] != "summary" or baseline["faults"] or not 0 <= untrained <= 1:
        return dict(seed=seed, ok=False, error="invalid untrained score")
    command = ["./metalpuffer", *map(str, flags + marks), "--jsonl", "-"]
    if save:
        command += ["--save-dir", str(save)]
    begin = time.monotonic()
    done = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=1800)
    seconds = time.monotonic() - begin
    if done.returncode:
        return dict(seed=seed, ok=False, error=(done.stderr.strip().splitlines() or ["no message"])[-1])
    records = [json.loads(line) for line in done.stdout.splitlines()]
    last = records[-1]
    final = [r for r in records if r["type"] == "policy" and r["steps"] == budget]
    if (last["type"] != "summary" or last["faults"] or len(final) != FOURROOMS_POLICIES
            or last["training_decisions"] != FOURROOMS_POLICIES * budget):
        return dict(seed=seed, ok=False, error="incomplete or faulty run")
    final.sort(key=lambda r: r["learner"])
    for i, row in enumerate(final):
        if (row["learner"] != i or row["seed"] != seed + i or row["faults"]
                or row["eval_episodes"] != GAMES or not 0 <= row["eval_success"] <= 1):
            return dict(seed=seed, ok=False, error=f"invalid final policy {i}")
    wins = [r["eval_success"] for r in final]
    if not math.isclose(last["success"], sum(wins) / len(wins), abs_tol=1e-9):
        return dict(seed=seed, ok=False, error="summary disagrees with final policies")
    return dict(
        seed=seed, ok=True, untrained=untrained, sps=last["sps"], train_s=last["train_s"], success=last["success"],
        launch_to_exit_s=seconds, faults=last["faults"], decisions=last["training_decisions"],
        wins=wins, digests=[r["eval_digest"] for r in final],
    )


def run_fourrooms(folder, options):
    build([("the trainer", ["make", "-j4", "metalpuffer"])])
    before = machine()
    print(f"FourRooms on {before['chip']}. {options.runs} launches of {FOURROOMS_POLICIES:,} policies.")
    if options.benchmark == "fourrooms-400k":
        print("Optional 400k recipe tuned on FourRooms. New policies walk forward more often. "
              "It failed the paired study's minimum-win rule. See bench/fewer_decisions/TAIL_RESULTS.md.")
    rows = []
    for i in range(options.runs):
        last = i == options.runs - 1
        row = fourrooms_launch(options.seed + i * FOURROOMS_POLICIES, folder / "weights" if last else None,
                               options.benchmark)
        rows.append(row)
        if row["ok"]:
            print(f"  seeds from {row['seed']}  {row['sps'] / 1e6:.2f}M decisions/s  "
                  f"{row['success']:.2%} of games won  {row['launch_to_exit_s']:.1f} s", flush=True)
        else:
            print(f"  seeds from {row['seed']}  FAILED  {row['error']}", flush=True)
    result = summary.fourrooms(rows, FOURROOMS_TARGET, POLICY_TARGET)
    if result["finished"]:
        print(f"\n{result['policies_at_target']:,} of {result['policies']:,} policies won at least "
              f"{POLICY_TARGET:.0%} of 100 games. Lowest {result['lowest_policy']:.0%}.")
        print(f"They won {result['success']['mean']:.2%} of their final games, against "
              f"{result['untrained']:.2%} before training.")
        print("They see a 5x5 patch, their position and the way to the goal, not MiniGrid's 7x7 view.")
        print(f"Median {result['decisions_per_s']['median'] / 1e6:.2f}M training decisions/s, "
              f"{result['launch_to_exit_s']['median']:.1f} s from launch to exit.")
    return before, rows, result


def save(folder, name, before, rows, result):
    record = dict(benchmark=name, before=before, after=machine(), result=result, launches=rows)
    (folder / "result.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    plain = [k for k in sorted({k for r in rows for k in r}) if k not in ("wins", "digests")]
    with (folder / "launches.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, plain, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


BENCHMARKS = {
    "breakout": (run_breakout, 280000, 30),
    "cpu-breakout": (run_cpu_breakout, 290000, 30),
    "fourrooms": (run_fourrooms, 30000001, 10),
    "fourrooms-400k": (run_fourrooms, 30000001, 10),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("benchmark", choices=BENCHMARKS)
    p.add_argument("--runs", type=int, help="How many counted launches. The default is the published count.")
    p.add_argument("--seed", type=int, default=os.environ.get("REPRO_SEED") or None,
                   help="First seed. Defaults to REPRO_SEED or the original block.")
    p.add_argument("--crosscheck", type=int, default=1, help="Breakout policies to replay in the original scorer.")
    p.add_argument("--out", type=Path, help="A new folder for the results.")
    options = p.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        sys.exit("This needs an Apple silicon Mac and a native arm64 terminal.")
    job, seed, runs = BENCHMARKS[options.benchmark]
    options.seed = seed if options.seed is None else options.seed
    options.runs = runs if options.runs is None else options.runs
    if options.runs < 1 or options.seed < 0 or options.crosscheck < 1:
        p.error("--runs and --crosscheck must be positive and --seed must be nonnegative")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = (options.out or HERE / "runs" / f"{options.benchmark}-{stamp}").resolve()
    folder.mkdir(parents=True, exist_ok=False)
    before, rows, result = job(folder, options)
    save(folder, options.benchmark, before, rows, result)
    print(f"Saved to {folder.relative_to(ROOT) if ROOT in folder.parents else folder}")
    found = summary.problems(result)
    if found:
        sys.exit(f"NOT REPRODUCED: {'; '.join(found)}.")
    print("LEARNING REPRODUCED. Times depend on your Mac and are not part of this verdict.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""One launch per seed in order. Run crosschecks separately after the last launch."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import traceback

from oracle import HERE, N, OFFSET, ORIGINAL, QUEUE, ROOT, dump, require, sha
from run import standalone

SEEDS = list(range(266001, 266031))
FAST = HERE / "build/verify"


def plan():
    return dict(
        training_seeds=SEEDS,
        eval_offset=OFFSET,
        preset="gpu-short",
        games=N,
        workers=10,
        clocks=["before trainer spawn", "after trainer exit", "after gzip and SHA-256"],
        order="sequential one attempt, crosschecks after all timed runs",
        ceilings_s=dict(verification=0.100, launch_to_score_s=0.500),
        binaries={
            str(p.relative_to(ROOT)): sha(p)
            for p in (FAST, ROOT / "metalpuffer", ORIGINAL, QUEUE)
        },
        sources={
            p.name: sha(p)
            for p in sorted(HERE.iterdir())
            if p.suffix in {".py", ".h", ".c", ".sh"}
        },
    )


def measure_one(root, seed, checking):
    out = root / str(seed)
    log = root / f"{seed}-{'crosscheck' if checking else 'run'}.log"
    cmd = [sys.executable, HERE / "run.py", str(seed), out]
    if checking:
        cmd.extend(["--existing", "--crosscheck"])
    try:
        with log.open("x") as f:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        result = dict(seed=seed, rc=proc.returncode, ok=proc.returncode == 0)
        if result["ok"]:
            data = json.loads((out / "result.json").read_text())
            begin, end, done = data["ticks"]
            result.update(
                launch_to_exit_s=(end - begin) / 1e9,
                verification=(done - end) / 1e9,
                launch_to_score_s=(done - begin) / 1e9,
                sha256=sha(out / "episodes.csv.gz"),
            )
            if checking:
                result["identical"] = all(
                    (out / "crosscheck" / f"{arm}.csv.gz").read_bytes()
                    == (out / "episodes.csv.gz").read_bytes()
                    for arm in ("original", "queue")
                )
                result["ok"] = result["identical"]
    except Exception:
        result = dict(seed=seed, ok=False, error=traceback.format_exc())
    return result


def diagnose(root, probe, seed):
    out = root / str(seed)
    try:
        result = standalone(
            probe, "mpw:" + str(out / "net.mpw"), seed + OFFSET, out / "checked.csv.gz"
        )
        result.update(
            training_seed=seed,
            ok=(out / "checked.csv.gz").read_bytes()
            == (out / "episodes.csv.gz").read_bytes(),
        )
        return result
    except Exception:
        return dict(training_seed=seed, ok=False, error=traceback.format_exc())


def execute(root, mode, probe):
    if mode == "time":
        root.mkdir(parents=True, exist_ok=False)
        dump(root / "plan.json", plan())
    else:
        require((root / "time.json").is_file(), "finish the timed run first")
        recorded = json.loads((root / "plan.json").read_text())
        require(plan()["binaries"] == recorded["binaries"], "executables changed")
    # Exclusive reservation even when interrupted. Never relaunch missing rows.
    with (root / f"{mode}.started").open("x") as f:
        if mode == "diagnose":
            f.write(sha(probe) + "\n")
    if mode == "crosscheck":
        with ThreadPoolExecutor(6) as workers:
            rows = list(workers.map(lambda s: measure_one(root, s, True), SEEDS))
    elif mode == "diagnose":
        rows = [diagnose(root, probe, s) for s in SEEDS]
    else:
        rows = [measure_one(root, s, False) for s in SEEDS]
    dump(root / f"{mode}.json", rows)
    print(mode, sum(x["ok"] for x in rows), "/", len(rows))
    require(
        all(x["ok"] for x in rows), "failures retained in " + str(root / f"{mode}.json")
    )
    if mode == "time":
        for name in ("launch_to_exit_s", "verification", "launch_to_score_s"):
            values = [r[name] for r in rows]
            print(name, "median", median(values), "worst", max(values))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["time", "crosscheck", "diagnose"])
    p.add_argument("output", type=Path)
    p.add_argument("--probe", type=Path)
    opts = p.parse_args()
    if (opts.mode == "diagnose") != (opts.probe is not None):
        p.error("use --probe only with diagnose")
    execute(
        opts.output.resolve(), opts.mode, opts.probe.resolve() if opts.probe else None
    )

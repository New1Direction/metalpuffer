"""Run a recorded FlashPPO configuration or verify both ten-seed confirmation series.

From the repository root, run 'make && make examples', then
'python3 bench/breakout_1s/run.py verify'. Raw results go to runs/<timestamp>.
"""

import argparse
import csv
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from summarize import parse_out  # noqa: E402

WINNER = "h49"


def recipes():
    with (HERE / "experiments.jsonl").open() as handle:
        data = [json.loads(line) for line in handle]
    result = {r["name"]: r for r in data}
    if len(result) != len(data):
        raise ValueError("duplicate trial name")
    return result


def seeds(recipe):
    first = recipe["seeds"]
    return range(first, first + 10)


def crossings(rows):
    """First hit and start of the final unbroken run, or empty for no hit."""
    first = sustained = None
    for r in rows:
        if r["ep_return"] < 20:
            sustained = None
        else:
            first = first or r
            sustained = sustained or r
    return first or {}, sustained or {}


def read_run(folder, recipe, seed):
    out = folder / f"{seed}.out"
    console = out.read_text()
    finished = parse_out(out)
    match = re.search(r"Finished breakout \(gpu-mlp-fp16\): steps=(\d+)", console)
    if not match or "FlashPPO minibatch" not in console or "NaNs=NO" not in console or "NaNs=YES" in console:
        raise ValueError(f"{out}: expected GPU FlashPPO with no NaNs")
    with (folder / f"{seed}.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    flags = shlex.split(recipe["flags"])

    def value(flag):
        return int(flags[flags.index(flag) + 1])

    batch = value("--num-envs") * value("--bptt")
    if len(rows) < 2 or len(rows) != (value("--total-steps") + batch - 1) // batch:
        raise ValueError(f"{out}: incomplete training")
    for i, row in enumerate(rows, 1):
        if not all(math.isfinite(v) for v in row.values()):
            raise ValueError(f"{out}: nonfinite metric at iteration {i}")
        if row["elapsed_s"] <= (rows[i - 2]["elapsed_s"] if i > 1 else 0):
            raise ValueError(f"{out}: non-increasing time at iteration {i}")
        if row["iter"] != i or row["steps"] != i * batch:
            raise ValueError(f"{out}: incorrect step count at iteration {i}")
    last = rows[-1]
    # The console rounds SPS to integers and return to three decimal places.
    if not finished["sps"] or finished["ret"] is None:
        raise ValueError(f"{out}: incomplete final summary")
    seconds = last["steps"] / finished["sps"]
    if (
        last["steps"] != int(match[1])
        or abs(seconds - last["elapsed_s"]) > 0.000051
        or abs(last["sps"] - finished["sps"]) > 0.56
        or finished["sps"] != finished["trained_sps"]
        or abs(finished["ret"] - last["ep_return"]) > 0.00051
    ):
        raise ValueError(f"{out}: console and JSONL disagree")
    first, sustained = crossings(rows)
    steady_s = last["elapsed_s"] - rows[0]["elapsed_s"]
    return dict(
        trial=recipe["name"],
        seed=seed,
        steps=last["steps"],
        seconds=last["elapsed_s"],
        sps=finished["sps"],
        final=finished["ret"],
        json_return=last["ep_return"],
        nans=0,
        first_steps=first.get("steps"),
        first_s=first.get("elapsed_s"),
        sustained_steps=sustained.get("steps"),
        sustained_s=sustained.get("elapsed_s"),
        steady_sps=round((last["steps"] - batch) / steady_s),
        fixed_ms=round(1000 * (rows[0]["elapsed_s"] - steady_s / (len(rows) - 1)), 4),
        process_s=round(float((folder / f"{seed}.wall").read_text()), 6),
    )


def write_csv(file, rows):
    with file.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def passes(rows, recipe):
    # Check both representations at the rounding boundary.
    for times in ([r["seconds"] for r in rows], [r["steps"] / r["sps"] for r in rows]):
        if (
            not times
            or not all(math.isfinite(t) and t > 0 for t in times)
            or median(times) >= 1
            or max(times) >= 1.10
        ):
            return False
    return [r["seed"] for r in rows] == list(seeds(recipe)) and all(
        r["nans"] == 0 and r["final"] >= 20 and r["json_return"] >= 20 for r in rows
    )


def run(recipe, dest):
    folder = dest / recipe["name"]
    folder.mkdir(parents=True)
    flags = shlex.split(recipe["flags"])
    env = {k: v for k, v in os.environ.items() if not k.startswith("MP_")}
    env.update(recipe["settings"])
    rows = []
    for seed in seeds(recipe):
        log = folder / f"{seed}.jsonl"
        cmd = ["caffeinate", "-i", "-s", "./metalpuffer", *flags, "--seed", str(seed), "--log", str(log)]
        t0 = time.perf_counter_ns()
        p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
        wall = (time.perf_counter_ns() - t0) * 1e-9
        (folder / f"{seed}.wall").write_text(str(wall))
        (folder / f"{seed}.out").write_text(p.stdout + p.stderr)
        p.check_returncode()
        row = read_run(folder, recipe, seed)
        rows.append(row)
        print("{trial} {seed} {seconds:.4f} s  {steps} steps  {sps} SPS  {final:.3f} return".format(**row))
    write_csv(folder / "results.csv", rows)
    ok = passes(rows, recipe)
    times = [r["seconds"] for r in rows]
    print(
        "PASS 10/10" if ok else "FAIL",
        recipe["name"],
        f"median {median(times):.5f} s, "
        f"worst {max(times):.4f} s, min return {min(r['json_return'] for r in rows):.5f}, 0 NaNs",
    )
    return ok


def main():
    configs = recipes()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trial",
        choices=["verify", *configs],
        metavar="NAME",
        help="verify for both confirmation blocks, or one name from experiments.jsonl (e.g. readme)",
    )
    parser.add_argument(
        "--output", type=Path, default=HERE / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    parser.add_argument("--first-seed", type=int, help="use the next ten consecutive seeds starting here")
    args = parser.parse_args()
    names = [WINNER + "_cold", WINNER + "_warm"] if args.trial == "verify" else [args.trial]
    if args.first_seed is not None:
        for name in names:
            configs[name]["seeds"] = args.first_seed
    if args.trial == "verify":
        cold, warm = (configs[n] for n in names)
        if (
            cold["flags"] != warm["flags"]
            or cold["seeds"] != warm["seeds"]
            or cold["settings"] != {**warm["settings"], "MP_NO_PSO_CACHE": "1"}
            or "MP_NO_PSO_CACHE" in warm["settings"]
        ):
            raise ValueError("expected identical settings except the cold pipeline cache override")
    results = [run(configs[name], args.output.resolve()) for name in names]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())

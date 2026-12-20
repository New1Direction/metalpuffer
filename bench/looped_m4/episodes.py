#!/usr/bin/env python3
"""Audit every reference episode in the final trial. Optionally rescore the saved policies."""
import argparse
import csv
import json
import statistics
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import run_bench as bench
from verify_t700 import HERE, read_arm, require, validate_fresh

ARCHIVE = HERE / "profiles/episodes_601.csv"
FIELDS = ["env", "episode", "score", "frames", "steps", "truncated"]


def rescore(root, name, run, directory):
    label = f"{name} s{run['seed']}"
    model = root / "runs" / name / f"s{run['seed']}" / "ck.mpw"
    require(bench.evaluate.sha256_file(model) == run["mpw_sha256"], f"{label}: model checksum")
    target = directory / f"{name}_{run['seed']}.csv"
    cmd = [bench.evaluate.EVALUATOR, "--policy", f"mpw:{model}", "--episodes-csv", target]
    for key, value in bench.FINAL.items():
        cmd += ["--" + key.replace("_", "-"), str(value)]
    response = subprocess.run(cmd, cwd=bench.REPO, capture_output=True, text=True, check=True, timeout=600)
    report = json.loads(response.stdout)
    report.pop("policy")
    report.pop("wall_s")
    require(report == {k: v for k, v in run["eval"].items() if k != "wall_s"}, f"{label}: score did not reproduce")
    with target.open(newline="") as f:
        rows = csv.DictReader(f)
        require(rows.fieldnames == FIELDS, f"{label}: unexpected columns")
        return [(name, run["seed"], *(r[k] for k in FIELDS)) for r in rows]


def audit(file, records):
    episodes = defaultdict(list)
    with file.open(newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == ["arm", "seed", *FIELDS], "incorrect episode CSV header")
        for row in reader:
            episodes[row["arm"], int(row["seed"])].append(row)
    require(episodes.keys() == records.keys(), "missing or extra policy")
    for key, run in records.items():
        rows, report = episodes[key], run["eval"]
        require(len(rows) == report["episodes"] and sorted(int(r["env"]) for r in rows) == list(range(report["envs"])),
                f"{key}: expected one episode per environment")
        require(all(r["episode"] == "0" and r["truncated"] in ("0", "1") and
                    0 < int(r["steps"]) <= report["max_steps"] and
                    (r["truncated"] == "0" or int(r["steps"]) == report["max_steps"]) for r in rows),
                f"{key}: wrong episode or cap")
        scores = [float(r["score"]) for r in rows]
        metrics = dict(score_mean=statistics.fmean(scores), score_sd=statistics.stdev(scores),
                       score_min=min(scores), score_max=max(scores), score_median=statistics.median(scores),
                       score_q25=bench.percentile(scores, .25), score_q75=bench.percentile(scores, .75),
                       frames_mean=statistics.fmean(float(r["frames"]) for r in rows),
                       steps_mean=statistics.fmean(int(r["steps"]) for r in rows),
                       agent_steps=sum(int(r["steps"]) for r in rows), truncated=sum(int(r["truncated"]) for r in rows))
        for field, value in metrics.items():
            # breakout_eval prints its floating-point summaries with nine significant digits.
            require(float(format(value, ".9g")) == report[field], f"{key}: {field} mismatch")
    print(f"Verified {sum(map(len, episodes.values())):,} reference episodes across {len(records)} final policies")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE, help="trial directory with results/ and runs/")
    parser.add_argument("--rescore", action="store_true", help="evaluate saved MPWs and compare with original scores")
    parser.add_argument("--csv", type=Path, default=ARCHIVE, help="new output with --rescore, otherwise input")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    arms = [read_arm(root, name) for name in ("final_main", "final_candidate")]
    validate_fresh(*arms, final=True)
    records = {(d["row"], r["seed"]): r for d in arms for r in d["runs"]}
    if args.rescore:
        require(not args.csv.exists(), "select a new file with --csv to keep the previous results")
        with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(rescore, root, name, r, Path(temp)) for (name, _), r in records.items()]
            staged = Path(temp) / "episodes.csv"
            with staged.open("w", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(["arm", "seed", *FIELDS])
                for job in jobs:
                    writer.writerows(job.result())
            audit(staged, records)
            with args.csv.open("xb") as destination:
                destination.write(staged.read_bytes())
    else:
        audit(args.csv, records)


if __name__ == "__main__":
    main()

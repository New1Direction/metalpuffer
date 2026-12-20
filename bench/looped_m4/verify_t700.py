#!/usr/bin/env python3
"""Audit recorded data, optionally recomputing it from JSONL. Only --holdout can pass the target."""
import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

import run_bench as bench
from analysis import stats
from paired import learning_kept, paired_comparison

HERE = Path(__file__).resolve().parent
FRESH = list(range(501, 513))
MAIN = "020f617ced27b067c08ea1289c3b2ff261e29e7c"
CANDIDATE = "4439462c86d8f692d98e8ec8b925de88e420f584"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_arm(root, name):
    file = root / "results" / name
    data = json.loads(Path(f"{file}.json").read_text())
    require(data["row"] == name, f"{name}: incorrect arm")
    with Path(f"{file}.csv").open(newline="") as f:
        actual = list(csv.DictReader(f))
    keys = {k for r in data["runs"] for k, v in r.items() if not isinstance(v, (list, dict))}
    expected = [{k: str(r[k]) if r.get(k) is not None else "" for k in keys} for r in data["runs"]]
    require(actual == expected, f"{name}: CSV and JSON records disagree")
    return data


def check_logs(root, name, r, flags):
    folder = root / "runs" / name / f"s{r['seed']}"
    out = (folder / "stdout.log").read_text()
    err = (folder / "stderr.log").read_text()
    metrics = bench.parse_train_jsonl(folder / "train.jsonl", out)
    metrics.update(bench.parse_time_l(err))
    for key, value in metrics.items():
        require(value == r[key], f"{folder}: {key} differs from training log")
    require("GPU: Apple M4 |" in out and "Env 'puffer_breakout'" in out, f"{folder}: hardware or environment")
    require("NaNs=NO" in out and "using the generic pipeline" not in err, f"{folder}: NaN or pipeline warning")
    if name.startswith("fresh_"):
        require(all(line in out.splitlines() for line in r["dispatch"]), f"{folder}: dispatch record")
        for file, key in (("ck", "checkpoint_sha256"), ("ck.mpw", "mpw_sha256")):
            require(bench.evaluate.sha256_file(folder / file) == r[key], f"{folder}: {file} checksum")

    def opt(key, default):
        return flags[flags.index(key) + 1] if key in flags else default
    depth = opt("--loop-depth", "1")
    arch = f"arch={opt('--arch', 'mingru')}(L={opt('--layers', '4')},"
    if depth != "1":
        arch += f"R={depth},"
    arch += f"H={opt('--hidden', '32')})"
    require(arch in out, f"{folder}: expected {arch}")
    if name.startswith("c12_mlp_"):
        require("FlashPPO minibatch" in out, f"{folder}: missing FlashPPO")
    if name.startswith("c12_"):
        require("Rollout autotune:" in out, f"{folder}: rollout choice missing")


def audit(root, logs):
    rows = runs = iters = episodes = reached = stalls = 0
    seen = set()
    for file in sorted((HERE / "specs").glob("*.json")):
        spec = json.loads(file.read_text())
        if spec.get("order") != "recorded":
            continue
        seeds = bench.parse_seeds(spec["seeds"])
        require(not set(seeds).intersection(FRESH), f"{file}: development seed used for validation")
        arms, _ = bench.run_plan(spec, seeds)
        for name, arm in arms.items():
            require(name not in seen, f"{name}: repeated arm")
            seen.add(name)
            data = read_arm(root, name)
            require(data["flags"] == arm["flags"], f"{name}: flags differ from spec")
            require([r["seed"] for r in data["runs"]] == seeds, f"{name}: missing or duplicate seed")
            budget = int(data["flags"][data["flags"].index("--total-steps") + 1])
            rows += 1
            for r in data["runs"]:
                label = f"{name} seed {r['seed']}"
                require(r["commit"] == arm["revision"][:8] and not r["dirty"], f"{label}: revision")
                require(r["steps"] == budget and not r["exit_code"], f"{label}: incomplete training")
                require(r["reached_700"] == (r["peak_return"] >= 700), f"{label}: inconsistent success")
                require(r.get("eval_episodes", 0) == (1024 if spec["evaluate"] else 0), f"{label}: evaluation")
                if spec["evaluate"]:
                    require(math.isfinite(r["eval_score"]), f"{label}: missing CPU score")
                if logs:
                    check_logs(root, name, r, data["flags"])
                runs += 1
                iters += r["iters"]
                episodes += r.get("eval_episodes", 0)
                reached += int(bench.reached(r))
                stalls += int(r["stalled"])
    require((rows, runs, iters, episodes) == (49, 237, 101232, 199680), "incomplete development archive")
    print(f"Recorded data verified | {rows} arms, {runs} runs, {iters} iterations, {episodes} CPU episodes")
    print(f"Reached 700 on {reached}/{runs} runs across all stages. Retained {stalls} stalled runs.")
    print("Development data only. Fresh validation requires --holdout.")


def paired_results(base, candidate):
    """Bootstrap over seeds. Preserve pairing when taking the difference of medians."""
    a, b = [sorted(d["runs"], key=lambda r: r["seed"]) for d in (base, candidate)]
    seeds = [r["seed"] for r in a]
    require(seeds == [r["seed"] for r in b] and len(set(seeds)) == len(seeds), "unpaired or duplicate seeds")
    result = {}
    for metric in ("eval_score", "train_700_s"):
        pair = paired_comparison(base, candidate, metric)
        result[metric] = {k: pair[k] for k in ("mean_diff", "bootstrap_ci", "signflip_p")}
        result[metric]["paired_t_ci"] = pair["t"]["ci"]
        if metric == "eval_score":
            result["learning_kept"], result["learning_reason"] = learning_kept(pair)
            result["margin"] = -0.02 * pair["base_mean"]
            result["noninferior"] = pair["bootstrap_ci"][0] >= result["margin"]
    x, y = [[r["train_700_s"] for r in group] for group in (a, b)]
    result["median_s"] = statistics.median(y)
    result["median_ci"] = stats.bootstrap_ci(y, stat=statistics.median, method="percentile")
    result["median_diff"] = statistics.median(y) - statistics.median(x)
    def diff(indices):
        return statistics.median(y[int(i)] for i in indices) - statistics.median(x[int(i)] for i in indices)
    result["median_diff_ci"] = stats.bootstrap_ci(range(len(x)), stat=diff, method="percentile")
    return result


def validate_fresh(base, candidate):
    spec = json.loads((HERE / "specs/holdout.json").read_text())
    arms, plan = bench.run_plan(spec, FRESH)
    for d, name, sha, ref in ((base, "fresh_main", MAIN, "orig_mingru"),
                              (candidate, "fresh_mingru_m4", CANDIDATE, "c12_mingru_M4")):
        original = json.loads((HERE / "results" / f"{ref}.json").read_text())
        require(d["row"] == name and not d.get("env"), f"{name}: wrong workload or environment overrides")
        require(d["flags"] == arms[name]["flags"] == original["flags"], f"{name}: changed hyperparameters")
        require([r["seed"] for r in d["runs"]] == FRESH, f"{name}: expected seeds 501-512 exactly once")
        require(len({r["binary_sha16"] for r in d["runs"]}) == 1, f"{name}: mixed binaries")
        for r in d["runs"]:
            label = f"{name} seed {r['seed']}"
            require(r["order"] == plan.index((r["seed"], name)), f"{label}: wrong run order")
            require(r["commit"] == sha and not r["dirty"], f"{label}: wrong build")
            require(bench.reached(r) and r.get("asleep_s") == 0, f"{label}: failed or interrupted run")
            require(r["steps"] == 54919168 and r["iters"] == 419, f"{label}: incomplete training")
            require(0 < r["train_700_s"] <= r["engine_wall_s"] and r["peak_return"] >= 700
                    and 0 < r["train_700_steps"] <= r["steps"], f"{label}: invalid threshold")
            info = "\n".join(r["dispatch"])
            require("GPU: Apple M4 |" in info and "Env 'puffer_breakout': arch=mingru(L=4,H=32)" in info
                    and "CPU+SME2 share:" in info, f"{label}: unexpected dispatch")
            ev = r["eval"]
            require(ev["policy_kind"] == "metalpuffer" and ev["protocol"] == "fixed"
                    and all(ev[k] == v for k, v in bench.FINAL.items())
                    and ev["episodes"] == r["eval_episodes"] == 1024 and not ev.get("error")
                    and ev["score_mean"] == r["eval_score"] and math.isfinite(r["eval_score"]),
                    f"{label}: wrong evaluation protocol or score")
            for key in ("checkpoint_sha256", "mpw_sha256"):
                require(re.fullmatch(r"[0-9a-f]{64}", r[key]), f"{label}: missing {key}")
    return paired_results(base, candidate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", action="store_true", help="also check local, untracked train.jsonl logs")
    parser.add_argument("--holdout", action="store_true", help="require the actual fresh paired trial")
    parser.add_argument("--root", type=Path, default=HERE)
    args = parser.parse_args()
    if not args.holdout:
        audit(args.root, args.logs)
        return 0
    data = [read_arm(args.root, name) for name in ("fresh_main", "fresh_mingru_m4")]
    for d in data:
        print(json.dumps(bench.summarize_arm(d), indent=2))
        if args.logs:
            for r in d["runs"]:
                check_logs(args.root, d["row"], r, d["flags"])
    outcome = validate_fresh(*data)
    print(json.dumps(outcome, indent=2))
    if outcome["median_s"] >= 4 or not outcome["learning_kept"] or not outcome["noninferior"]:
        print("TARGET MISSED")
        return 1
    print("TARGET PASS | 12/12 paired seeds, 12,288 CPU episodes per build, median < 4s, quality retained")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        sys.exit(f"UNVERIFIED | {exc}")

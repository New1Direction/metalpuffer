#!/usr/bin/env python3
"""Verify the development archive, the first held-out trial or the independently selected final trial."""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import struct
import subprocess
import sys
from pathlib import Path

import run_bench as bench
from analysis import stats
from paired import learning_kept, paired_comparison

HERE = Path(__file__).resolve().parent
FRESH = list(range(501, 513))
FINAL_SEEDS = list(range(601, 613))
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
    marker = "NaNs=YES" if r["nonfinite"] else "NaNs=NO"
    require(marker in out and "using the generic pipeline" not in err, f"{folder}: NaN or pipeline mismatch")
    if "dispatch" in r:
        require(all(line in out.splitlines() for line in r["dispatch"]), f"{folder}: dispatch record")
    if "eval" in r:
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
    if "eval" in r:
        # The v6 MPInferHeader adds the loop count after 32 uint32 fields in v5.
        with (folder / "ck.mpw").open("rb") as f:
            header = struct.unpack("<33I", f.read(33 * 4))
        expected = (0x3157504D, 6 if int(depth) > 1 else 5, 118, int(opt("--hidden", "32")),
                    int(opt("--layers", "4")))
        require(header[:5] == expected and header[25] == int(opt("--arch", "mingru") == "mlp"),
                f"{folder}: wrong MPW format or architecture")
        if int(depth) > 1:
            require(header[32] == int(depth), f"{folder}: incorrect MPW loop count")
    if name.startswith(("c12_mlp_", "balanced_opt_")):
        require("FlashPPO minibatch" in out, f"{folder}: missing FlashPPO")
    if name.startswith(("c12_", "balanced_opt_")):
        require("Rollout autotune:" in out, f"{folder}: rollout choice missing")


def check_evaluation(r, label):
    ev = r["eval"]
    require(ev["policy_kind"] == "metalpuffer" and ev["protocol"] == "fixed"
            and all(ev[k] == v for k, v in bench.FINAL.items())
            and ev["episodes"] == r["eval_episodes"] == 1024 and not ev.get("error")
            and ev["score_mean"] == r["eval_score"] and math.isfinite(r["eval_score"]),
            f"{label}: wrong evaluation protocol or score")
    for key in ("checkpoint_sha256", "mpw_sha256"):
        require(re.fullmatch(r"[0-9a-f]{64}", r[key]), f"{label}: missing {key}")


def audit(root, logs):
    rows = runs = iters = episodes = reached = stalls = failures = 0
    legacy = [0, 0, 0, 0]
    seen = set()
    for file in sorted((HERE / "specs").glob("*.json")):
        spec = json.loads(file.read_text())
        if file.stem in ("holdout", "final"):
            continue
        recorded = spec.get("order") == "recorded"
        seeds = bench.parse_seeds(spec["seeds"])
        require(not set(seeds).intersection(FRESH + FINAL_SEEDS), f"{file}: development seed used for validation")
        arms, plan = bench.run_plan(spec, seeds)
        for name, arm in arms.items():
            require(name not in seen, f"{name}: repeated arm")
            seen.add(name)
            data = read_arm(root, name)
            require(data["flags"] == arm["flags"], f"{name}: flags differ from spec")
            require([r["seed"] for r in data["runs"]] == seeds, f"{name}: missing or duplicate seed")
            budget = int(data["flags"][data["flags"].index("--total-steps") + 1])
            gate = arm.get("loop_gate_init")
            if gate is not None:
                source = subprocess.check_output(["git", "show", f"{arm['revision']}:src/network.mm"],
                                                 cwd=bench.REPO, text=True)
                expected_hash = hashlib.sha256(bench.gate_source(source, gate).encode()).hexdigest()
            rows += 1
            legacy[0] += int(recorded)
            for r in data["runs"]:
                label = f"{name} seed {r['seed']}"
                revision = arm["revision"][:8] if recorded else arm["revision"]
                require(r["commit"] == revision and r["dirty"] == (gate is not None), f"{label}: revision")
                if gate is not None:
                    require(r["loop_gate_init"] == gate and r["network_sha256"] == expected_hash,
                            f"{label}: gate experiment source mismatch")
                if recorded:
                    legacy[1] += 1
                    legacy[2] += r["iters"]
                    legacy[3] += r.get("eval_episodes", 0)
                else:
                    require(r["order"] == plan.index((r["seed"], name)), f"{label}: order")
                    require(data["env"] == arm.get("env", {}), f"{label}: environment overrides")
                if r.get("error"):
                    require(r["nonfinite"] and r["exit_code"] != 0 and 0 < r["steps"] <= budget
                            and not r.get("reached_700") and "eval_score" not in r and "eval" not in r,
                            f"{label}: invalid failure record")
                    failures += 1
                    print(f"Retained failure | {label}, {r['error']}, {r['iters']} logged iterations")
                else:
                    require(r["steps"] == budget and not r["exit_code"] and not r["nonfinite"],
                            f"{label}: incomplete or invalid training")
                require(r["reached_700"] == (r["peak_return"] >= 700), f"{label}: inconsistent success")
                scored = spec["evaluate"] and not r.get("error")
                require(r.get("eval_episodes", 0) == (1024 if scored else 0), f"{label}: evaluation")
                if scored:
                    if not recorded:
                        check_evaluation(r, label)
                    require(r.get("export_revision") == spec.get("export_revision"), f"{label}: exporter revision")
                    if spec.get("export_revision"):
                        require(spec["export_revision"] == CANDIDATE and re.fullmatch(r"[0-9a-f]{16}", r["export_sha16"]),
                                f"{label}: wrong shared MPW exporter")
                    require(math.isfinite(r["eval_score"]), f"{label}: missing CPU score")
                if logs:
                    check_logs(root, name, r, data["flags"])
                runs += 1
                iters += r["iters"]
                episodes += r.get("eval_episodes", 0)
                reached += int(bench.reached(r))
                stalls += int(r["stalled"])
    require(legacy == [49, 237, 101232, 199680], "incomplete development archive")
    print(f"Recorded data verified | {rows} arms, {runs} runs, {iters} iterations, {episodes} CPU episodes")
    print(f"Reached 700 on {reached}/{runs} development runs | stalled runs {stalls} | runs with errors {failures}")
    print("Development data only. Use --holdout for the first trial and --final for final validation.")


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


def select_finalist():
    """Select on the development seeds alone. Recompute the choice when verifying the final trial."""
    spec = json.loads((HERE / "specs/stage5d_confirm12.json").read_text())
    seeds = list(range(301, 313))
    arms, plan = bench.run_plan(spec, seeds)
    control = read_arm(HERE, "orig_mingru")
    options = []
    for name, arm in arms.items():
        d = read_arm(HERE, name)
        require([r["seed"] for r in d["runs"]] == seeds, f"{name}: missing development seeds")
        require(d["flags"] == arm["flags"] and not d.get("env"), f"{name}: changed settings")
        for r in d["runs"]:
            require(r["commit"] == CANDIDATE and not r["dirty"] and plan[r["order"]] == (r["seed"], name),
                    f"{name}: wrong build or order")
            if not r.get("error"):
                check_evaluation(r, name)
        summary = bench.summarize_arm(d)
        kept, lower, eligible = None, None, False
        if summary["median_t700_s"] is not None and summary["mean_eval_score"] is not None:
            quality = paired_comparison(control, d, "eval_score")
            kept, _ = learning_kept(quality)
            lower = quality["bootstrap_ci"][0]
            eligible = kept and lower >= -0.02 * quality["base_mean"]
        options.append(dict(row=name, hits=summary["reached_700_count"], median_s=summary["median_t700_s"],
                            median_sps=summary["median_sps"], mean_eval=summary["mean_eval_score"],
                            quality_lower=lower, learning_kept=kept, eligible=eligible))
    valid = [row for row in options if row["eligible"]]
    require(valid, "no candidate met the development requirements")
    return {"selected_arm": min(valid, key=lambda row: row["median_s"])["row"], "options": options}


def validate_fresh(base, candidate, final=False):
    spec = json.loads((HERE / "specs" / ("final.json" if final else "holdout.json")).read_text())
    seeds = FINAL_SEEDS if final else FRESH
    names = ("final_main", "final_candidate") if final else ("fresh_main", "fresh_mingru_m4")
    ref_name = spec["selected_arm"] if final else "c12_mingru_M4"
    if final:
        require(ref_name == select_finalist()["selected_arm"], "final trial does not use the development winner")
    require(bench.parse_seeds(spec["seeds"]) == seeds and spec["evaluate"] and not spec.get("export_revision"),
            "unexpected trial plan")
    arms, plan = bench.run_plan(spec, seeds)
    require(tuple(arms) == names and sum(n == names[0] for _, n in plan[::2]) == 6, "unbalanced trial")
    for d, name, sha, ref in ((base, names[0], MAIN, "orig_mingru"),
                              (candidate, names[1], CANDIDATE, ref_name)):
        original = json.loads((HERE / "results" / f"{ref}.json").read_text())
        require([r["seed"] for r in original["runs"]] == list(range(301, 313)), f"{ref}: wrong development seeds")
        require(all(bench.reached(r) for r in original["runs"]), f"{ref}: incomplete development cohort")
        require(d["row"] == name and not d.get("env"), f"{name}: wrong workload or environment overrides")
        require(arms[name]["revision"] == sha and not arms[name].get("env")
                and arms[name].get("loop_gate_init") is None, f"{name}: changed build")
        require(d["flags"] == arms[name]["flags"] == original["flags"], f"{name}: changed hyperparameters")
        require([r["seed"] for r in d["runs"]] == seeds, f"{name}: expected seeds {seeds[0]}-{seeds[-1]} once")
        require(len({r["binary_sha16"] for r in d["runs"]}) == 1, f"{name}: mixed binaries")
        def option(flag):
            return d["flags"][d["flags"].index(flag) + 1]
        budget = int(option("--total-steps"))
        batch = int(option("--num-envs")) * int(option("--bptt"))
        arch = f"Env 'puffer_breakout': arch=mingru(L={option('--layers')},H=32)"
        require(option("--env-metal") == bench.ENV_PLUGIN and option("--arch") == "mingru"
                and option("--hidden") == "32" and "--m4-maxout" in d["flags"], f"{name}: wrong workload")
        for r in d["runs"]:
            label = f"{name} seed {r['seed']}"
            require(r["order"] == plan.index((r["seed"], name)), f"{label}: wrong run order")
            require(r["commit"] == sha and not r["dirty"], f"{label}: wrong build")
            require("export_revision" not in r, f"{label}: external checkpoint exporter")
            require(bench.reached(r) and r.get("asleep_s") == 0, f"{label}: failed or interrupted run")
            require(r["steps"] == budget == r["iters"] * batch, f"{label}: incomplete training")
            require(0 < r["train_700_s"] <= r["engine_wall_s"] and r["peak_return"] >= 700
                    and 0 < r["train_700_steps"] <= r["steps"], f"{label}: invalid threshold")
            info = "\n".join(r["dispatch"])
            require("GPU: Apple M4 |" in info and arch in info
                    and "CPU+SME2 share:" in info, f"{label}: unexpected dispatch")
            check_evaluation(r, label)
    return paired_results(base, candidate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", action="store_true", help="also check local, untracked train.jsonl logs")
    trial = parser.add_mutually_exclusive_group()
    trial.add_argument("--holdout", action="store_true", help="original paired trial, seeds 501-512")
    trial.add_argument("--select", action="store_true", help="recompute the choice using only seeds 301-312")
    trial.add_argument("--final", action="store_true", help="independent final trial, seeds 601-612")
    parser.add_argument("--root", type=Path, default=HERE)
    args = parser.parse_args()
    if args.select:
        print(json.dumps(select_finalist(), indent=2))
        return 0
    if not (args.holdout or args.final):
        audit(args.root, args.logs)
        return 0
    names = ("final_main", "final_candidate") if args.final else ("fresh_main", "fresh_mingru_m4")
    data = [read_arm(args.root, name) for name in names]
    for d in data:
        print(json.dumps(bench.summarize_arm(d), indent=2))
        if args.logs:
            for r in d["runs"]:
                check_logs(args.root, d["row"], r, d["flags"])
    outcome = validate_fresh(*data, final=args.final)
    print(json.dumps(outcome, indent=2))
    if outcome["median_s"] >= 4 or not outcome["learning_kept"] or not outcome["noninferior"]:
        print("TARGET MISSED")
        return 1
    print("TARGET PASS | 12/12 paired seeds, 12,288 CPU episodes per build, median < 4s, quality retained")
    if outcome["median_s"] < 3.5:
        print("STRETCH PASS | median < 3.50s")
    if bench.summarize_arm(data[1])["median_sps"] >= 13_000_000:
        print("THROUGHPUT PASS | median sustained rate at least 13M SPS")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        sys.exit(f"UNVERIFIED | {exc}")

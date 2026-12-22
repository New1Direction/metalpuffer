"""Check the compact DoorKey and KeyCorridor archives and regenerate their report."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign import TASKS
from check_population import compare, scores, stats
from learner_stats import RESAMPLES
from quality import GATES
from tables import LABELS, ci, num, pct, row, table
from validate import insist, io_check

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "raw" / "followup"
BLOCKS = {3: 12, 5: 4}
BUDGET = 1_000_000
N = 512
ARMS = {"metal": "Metal", "matched": "JAX"}


def size():
    """Only the sample size uses the first study's paired policies."""
    for task, blocks in BLOCKS.items():
        rewards = []
        for arm in ARMS:
            name = f"{TASKS[task]}-{BUDGET}-0-{arm}.npz"
            with np.load(ROOT.parent / "population" / name, allow_pickle=False) as data:
                rewards.append(data["reward"].astype(float))
        x, y = rewards
        insist(x.shape == y.shape == (N, 100), "planning cohort")
        wins = ((x > 0).mean(1) - (y > 0).mean(1)).std(ddof=1)
        relative = (x.mean(1) / x.mean() - y.mean(1) / y.mean()).std(ddof=1)
        planned = math.ceil(((1.96 + 0.842) * max(wins, relative) / 0.02) ** 2)
        insist(blocks == math.ceil(planned / N), "planned sample size", task)
        print(f"{LABELS[task]}: {planned:,} rounded up to {blocks * N:,} pairs")


def schedule():
    blocks = [(t, b) for t, n in BLOCKS.items() for b in range(n)]
    random.Random(13_001_701).shuffle(blocks)
    seen = dict.fromkeys(BLOCKS, 0)
    for task, block in blocks:
        order = list(ARMS)
        if (seen[task] + (task == 5)) % 2:
            order.reverse()
        seen[task] += 1
        for arm in order:
            yield dict(
                task=task,
                block=block,
                engine=arm,
                budget=BUDGET,
                learners=N,
                seed=13_000_001 + 10_000 * task + block * N,
                warm=False,
                objects=True,
                packed=arm == "matched",
                label=f"{TASKS[task]}-{BUDGET}-{block}-{arm}",
            )


def check_files(jobs):
    files = {"audit.json", "plan.json", "end.json"}
    for j in jobs:
        files.add(f"initial-{j['task']}-{j['block']}.npz")
        files.update(j["label"] + suffix for suffix in (".npz", ".jsonl.gz"))
    lines = []
    for name in sorted(files):
        digest = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}")
    insist(lines == (ROOT / "SHA256SUMS").read_text().splitlines(), "archive checksums")


def check_launch(job, r, previous, navix):
    name, task, mode = job["label"], job["task"], job["engine"]
    log = ROOT / (name + ".jsonl.gz")
    insist(hashlib.sha256(log.read_bytes()).hexdigest() == r["jobs_sha256"], "log", name)
    with gzip.open(log) as f:
        run, sensor = map(json.loads, f)
    insist(
        run["job"] == job
        and run["ok"]
        and run["rc"] == 0
        and run["archive_sha256"] == r["archive_sha256"]
        and sensor["event"] == "power",
        "launch",
        name,
    )
    d = run["data"]
    insist(
        (r["task"], r["mode"], r["label"]) == (task, mode, name)
        and r["n"] == N
        and d["seeds"] == list(range(job["seed"], job["seed"] + N)),
        "identity",
        name,
    )
    insist(
        d["decisions"] == [BUDGET] * N
        and d["steps"] == r["decisions"] == N * BUDGET
        and d["envs"] == r["envs"] == 16 * N
        and d["optimizer_updates"] == r["updates"] == N * BUDGET // 400,
        "work",
        name,
    )

    start, end = d["train_start_ns"], d["train_end_ns"]
    insist(
        previous < run["launch_ns"] <= start < end <= run["exit_ns"] <= run["verified_ns"],
        "clock order",
        name,
    )
    if mode == "metal":
        (interval,) = io_check(run, dual_clock=True)["interval"]
        insist(
            d["platform"] == "Metal" and (start, end) == (interval["from_ns"], interval["done_ns"]),
            "Metal timing",
            name,
        )
        # The native training clock uses unadjusted uptime on macOS.
        elapsed = interval["uptime_done_ns"] - interval["uptime_from_ns"]
    else:
        insist(
            d["platform"] == d["backend_env"] == "cpu"
            and d["navix"] == navix
            and d["object_features"]
            and d["precision"] == "highest",
            "CPU NAVIX",
            name,
        )
        elapsed = end - start
    insist(
        r["clock_ok"]
        and r["train_s"] == d["train_s"]
        and math.isclose(elapsed * 1e-9, r["train_s"], abs_tol=0.001)
        and r["sps"] == d["steps"] / d["train_s"],
        "training time",
        name,
    )
    for endpoint, logged, reported in (
        ("exit_ns", "process_s", "launch_to_exit_s"),
        ("verified_ns", "through_score_s", "through_score_s"),
    ):
        duration = (run[endpoint] - run["launch_ns"]) * 1e-9
        insist(math.isclose(duration, run[logged]) and run[logged] == r[reported], endpoint, name)
    vm = run["vm"]
    insist(
        max(level for _, level in vm["samples"]) == r["max_pressure"] < 4
        and vm["after"]["Swapouts"] - vm["before"]["Swapouts"] == r["system_swapouts"],
        "memory counters",
        name,
    )

    with np.load(ROOT / (name + ".npz"), allow_pickle=False) as data:
        x = scores(data, job["seed"])
        insist(data["steps"].sum() == run["eval_decisions"] == r["eval_decisions"], "games", name)
    insist(
        stats(x) == r["outcomes"] and int((x[:, 1] >= GATES[task]).sum()) == r["solved"],
        "policy outcomes",
        name,
    )
    for i, key in enumerate(("mean_return", "success")):
        insist(math.isclose(x[:, i].mean(), r[key], abs_tol=1e-12) and r[key] == run[key], key, name)
    return x, run["verified_ns"]


def audit():
    jobs = list(schedule())
    check_files(jobs)
    plan = json.loads((ROOT / "plan.json").read_text())
    original = json.loads((ROOT.parent / "population" / "plan.json").read_text())
    end = json.loads((ROOT / "end.json").read_text())
    insist(
        plan["schedule"] == jobs
        and not plan["pilot"]
        and plan["platforms"] == "cpu"
        and all(plan[k] == original[k] for k in ("navix", "timeout", "qualification")),
        "follow-up protocol",
    )
    insist(all(plan["host"][k] == end[k] for k in ("sources", "binary")), "engine changed")
    data = json.loads((ROOT / "audit.json").read_text())
    insist(
        data["games"] == data["control_games"] == len(jobs) * N * 100 and RESAMPLES == 20_000,
        "game and bootstrap counts",
    )
    previous = 0
    samples = {}
    for job, record in zip(jobs, data["records"], strict=True):
        task, block = job["task"], job["block"]
        if (task, block, "initial") not in samples:
            with np.load(ROOT / f"initial-{task}-{block}.npz", allow_pickle=False) as controls:
                for key in ("initial", "uniform"):
                    samples[task, block, key] = scores(controls, job["seed"], key + "_")
        samples[task, block, job["engine"]], previous = check_launch(
            job, record, previous, plan["navix"]
        )

    # Pool blocks in seed order, regardless of their randomized launch order.
    results = {}
    for task, count in BLOCKS.items():
        arms = {
            arm: np.vstack([samples[task, b, arm] for b in range(count)])
            for arm in ("metal", "matched", "initial", "uniform")
        }
        result = compare(arms["metal"], arms["matched"], arms, task, BUDGET, seed=13_004_001 + task)
        results[task] = dict(comparison=result, outcomes={k: stats(x) for k, x in arms.items()})
        insist(results[task] == data["results"][str(task)], "paired estimates", task)
        print(LABELS[task], {label: result[arm]["result"] for arm, label in ARMS.items()})
    data["results"] = results
    return data


def report(data):
    lines = [
        "# More independent seed pairs for the two uncertain 1M comparisons",
        "",
        "[Follow-up design](FOLLOWUP_PLAN.md) · [First results](POPULATION.md) · "
        "[Run manifest](../raw/followup/plan.json) · [Reproduction](README.md#additional-seed-pairs)",
        "",
        "DoorKey and KeyCorridor were inconclusive for MetalPuffer against NAVIX in the "
        "first 512-pair comparison. These estimates use only new seeds. Neither this "
        "follow-up nor the preceding comparison changes the separate standalone "
        "[learning study](../QUALITY.md). Both use the matched full-board FP32 "
        "workload and the same 1M schedule on the base Apple M4. NAVIX runs on "
        "CPU JAX with a callback for the common games. MetalPuffer uses the GPU. "
        "No A100 comparison follows from this experiment.",
        "",
        f"The second CPU replay checked all **{data['games']:,} held-out games** from "
        f"the trained models and {data['control_games']:,} uniform and initial games. "
        "The same 100 episode seeds apply to each corresponding pair of exports. "
        "Action sampling during training differs between implementations.",
        "",
        "## Paired non-inferiority",
        "",
        "Each row tests the specified path against the other. Success differences "
        "are in percentage points. Use the lower bounds of two-sided 95% intervals "
        "from 20,000 resamples of complete paired policies. Require at least −2 points "
        "and a return ratio of at least 0.98, with the same absolute gates as before. "
        "The comparisons are individual and both directions are reported.",
        "",
    ]
    lines += table("Task|Pairs|Path|Win difference|95% CI|Return ratio|95% CI|Result")
    for t, n in BLOCKS.items():
        for arm, label in ARMS.items():
            q = data["results"][t]["comparison"][arm]
            bounds = q["intervals"]
            lines.append(
                row(
                    LABELS[t],
                    f"{n * N:,}",
                    label,
                    num(q["difference"] * 100, 3),
                    ci(bounds["success_difference"], 100, 3),
                    num(q["ratio"], 4),
                    ci(bounds["return_ratio"], 1, 4),
                    q["result"],
                )
            )
    lines += [
        "",
        "## Per-policy outcomes",
        "",
        "The two engines share the control policies. Each group contains 512 distinct "
        "policies and 8,192 training environments. The bottom decile is ranked for "
        "each metric separately. All seeds, including zero wins, enter the analysis.",
        "",
    ]
    lines += table("Task|Path|Target|Wins|Bottom 10% wins|Zero wins|Mean return|Median|SD|Bottom 10%")
    for t in BLOCKS:
        summary = data["results"][t]
        for k, label in ({"uniform": "Uniform", "initial": "Initial"} | ARMS).items():
            r = summary["outcomes"][k]
            w, v = r["wins"], r["reward"]
            lines.append(
                row(
                    LABELS[t],
                    label,
                    pct(summary["comparison"]["goal"]),
                    pct(w["mean"]),
                    pct(w["worst_decile"]),
                    r["zero"],
                    *[num(v[field], 4) for field in ("mean", "median", "sd", "worst_decile")],
                )
            )
    lines += [
        "",
        "## Repeated timings",
        "",
        "Each process completes 512 million decisions and 1,280,000 optimizer updates. "
        "Each group is timed once on a used system. Durations in seconds are medians "
        "over whole processes. The range includes every training process. "
        "Verified includes process launch, training, export and the CPU score. "
        "See [timing details](POPULATION.md#timing-and-throughput).",
        "",
    ]
    lines += table("Task|Path|Groups|Train s|Range|Million/s|Exit s|Verified s")
    for t, n in BLOCKS.items():
        for k, label in ARMS.items():
            group = [r for r in data["records"] if r["task"] == t and r["mode"] == k]
            insist(len(group) == n, "missing timing")
            times = [r["train_s"] for r in group]
            lines.append(
                row(
                    LABELS[t],
                    label,
                    n,
                    num(median(times), 3),
                    f"{min(times):.3f}–{max(times):.3f}",
                    num(median(r["sps"] for r in group) / 1e6, 3),
                    num(median(r["launch_to_exit_s"] for r in group), 3),
                    num(median(r["through_score_s"] for r in group), 3),
                )
            )
    lines += [
        "",
        "## All groups in collection order",
        "",
        "Clock links open process and sensor logs. Score links contain seeds, rewards, "
        "episode lengths and termination flags for each policy. Weights and optimizer "
        "traces are omitted.",
        "",
    ]
    lines += table("Task|First seed|Path|Train s|Wins|Mean return|Max pressure|System swap-outs")
    for j, r in zip(schedule(), data["records"], strict=True):
        prefix = "../raw/followup/" + j["label"]
        lines.append(
            row(
                LABELS[j["task"]],
                j["seed"],
                ARMS[j["engine"]],
                f"[{r['train_s']:.3f}]({prefix}.jsonl.gz)",
                f"[{pct(r['success'])}]({prefix}.npz)",
                num(r["mean_return"], 4),
                r["max_pressure"],
                r["system_swapouts"],
            )
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="write the regenerated report to a new file")
    args = parser.parse_args()
    size()
    text = report(audit())
    if args.report:
        with args.report.open("x") as out:
            out.write(text)
    insist(text.encode() == (HERE / "FOLLOWUP.md").read_bytes(), "report changed")
    print("PASS 32 launches, 3,276,800 games, 8,192 pairs and four directional tests")

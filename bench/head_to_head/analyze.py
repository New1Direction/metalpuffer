#!/usr/bin/env python3
"""Regenerate numerical summaries and figures from verified evidence, never historical controls."""

from __future__ import annotations
import argparse
import csv
import gzip
from pathlib import Path
from statistics import median, mean

from analysis_stats import (
    describe,
    log_crossing,
    paired,
    rate,
    survival,
    threshold_table,
)
from common import HERE, RAW, dump, read, require, sha
from design import P
import rescore
from review import supplemental
from session import crossing
from evidence import PHASES, check_sources, joint_gate, session

TRACKS = "ABH"
CLOCKS = (
    "launch_s",
    "init_s",
    "cold_s",
    "active_s",
    "sps",
    "steady_sps",
    "checkpoint_s",
    "cpu_fence_s",
    "pause_s",
    "teardown_s",
    "rss_bytes",
    "footprint_bytes",
)
FIELDS = (
    *CLOCKS,
    "startup_s",
    "export_s",
    "eval_s",
    "final_score",
    "score_over_864",
    "train_log_score",
    "launch_J",
    "launch_avg_W",
    "launch_peak_W",
    "active_avg_W",
    "active_peak_W",
    "J_per_M",
    "to_700_J",
    "memory_used_mib",
    "max_temp_c",
    "mean_sm_mhz",
)
BOUNDS = (1000000, 5000000, 10000000, 25000000, 50000000, 100000000)


def write_csv(file, rows):
    file.parent.mkdir(exist_ok=True, parents=True)
    with file.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def measurements(r, folder):
    j = r["job"]
    where = folder / j["phase"] / j["id"]
    row = dict(
        engine=j["backend"],
        phase=j["phase"],
        arm=j["arm"],
        config=j["config_name"],
        seed=j["seed"],
        eval_seed=j["eval_seed"],
        complete=r["complete"],
        error=r.get("error"),
        nonfinite=r.get("nonfinite"),
        inference=r.get("inference", {}).get("pass"),
        run_sha256=sha(where / "run.json"),
        final_steps=r["checkpoints"][-1]["steps"] if r["checkpoints"] else 0,
    )
    if j["phase"] != "thermal":
        for k in P["thresholds"]:
            for clock in ("train_s", "verified_s", "steps"):
                t, e = crossing(r, k, clock)
                row[f"{clock}_{k}_or_censor"] = t
                row[f"hit_{k}"] = bool(e)
            x = r.get("log_crossings", {}).get(str(k), {})
            row[f"log_s_{k}"] = x.get("active_s")
            row[f"log_steps_{k}"] = x.get("steps")
    if not r["complete"]:
        return row
    row.update({k: r[k] for k in CLOCKS})
    c = r["checkpoints"][-1]
    row.update(
        training_steps=j["steps"],
        frames=j["steps"] * 3,
        optimizer_updates=j["updates"],
        startup_s=r["launch_s"] + r["init_s"],
        export_s=sum(x["export_s"] for x in r["checkpoints"]),
        eval_s=sum(x["evaluation_s"] for x in r["checkpoints"]),
        final_score=c["score"],
        score_over_864=c["score"] / 864,
        final_episodes=c["episodes"],
        truncated=c["truncated"],
        max_score_episodes=c["max_score_episodes"],
        train_log_score=r["last_log"][
            "ep_return" if j["backend"] == "metal" else "env/score"
        ],
    )
    p = r.get("power") or {}
    for key, prefix in (
        ("launch_to_exit", "launch"),
        ("active", "active"),
        ("to_700", "to_700"),
    ):
        if p.get(key):
            for statistic in ("J", "avg_W", "peak_W"):
                row[prefix + "_" + statistic] = p[key][statistic]
    if p:
        row.update(power_scope=p["scope"], J_per_M=p.get("J_per_M"))
    with gzip.open(where / "sensor.csv.gz", "rt") as f:
        data = [
            x
            for x in csv.DictReader(f)
            if r["launch_ns"] <= int(x["monotonic_ns"]) <= r["exit_ns"]
        ]
    if data:
        row.update(
            samples=len(data),
            sensor_changes=sum(
                a["watts"] != b["watts"] for a, b in zip(data, data[1:])
            ),
        )
        for raw, key, reduce in (
            ("thermal_state", "max_thermal_state", max),
            ("temp_c", "max_temp_c", max),
            ("sm_mhz", "mean_sm_mhz", mean),
            ("used_mib", "memory_used_mib", max),
        ):
            vals = [float(x[raw]) for x in data if x.get(raw)]
            if vals:
                row[key] = reduce(vals)
    return row


def learning_curve(runs):
    by_budget = {}
    for r in runs:
        for x in r["checkpoints"]:
            by_budget.setdefault(x["ceiling"], []).append(x)
    result = []
    for b, items in sorted(by_budget.items()):
        require(len(set(c["steps"] for c in items)) == 1, "different step counts")
        row = {
            "budget": b,
            "steps": items[0]["steps"],
            "n": len(items),
            "episodes": sum(x["episodes"] for x in items),
            "train_s": median(x["train_s"] for x in items),
            "verified_s": median(x["verified_s"] for x in items),
            "score": describe([x["score"] for x in items]),
            "truncated": sum(x["truncated"] for x in items),
        }
        result.append(row)
    return result


def export_stats(records):
    traces = [r["inference"] for r in records if "decisions" in r.get("inference", {})]
    if not traces:
        return {}
    total = sum(x["decisions"] for x in traces)
    return {
        "evaluated": len(traces),
        "passes": sum(x["pass"] for x in traces),
        "decisions": total,
        "action_differences": {
            k: sum(x["different"][k] for x in traces) for k in ("greedy", "sampled")
        },
        "max_mean_tv": max(x["mean_tv"] for x in traces),
        "max_preprocessing_error": max(x["preprocessing_max_abs"] for x in traces),
        "peak_relative_rms": {
            k: max(x[k]["relative_rms"] for x in traces) for k in ("hidden", "logits")
        },
        "peak_absolute": {
            k: max(x[k]["max_abs"] for x in traces) for k in ("hidden", "logits")
        },
    }


def summarize(records, rows, phase):
    count = len(records)
    done = [x for x in rows if x["complete"]]
    summary = {
        "n": count,
        "complete": len(done),
        "nonfinite_reports": sum(r.get("nonfinite") is True for r in records),
        "evaluation_episodes": sum(r["final_episodes"] for r in done),
        "final_truncations": sum(r["truncated"] for r in done),
        "final_max_score_episodes": sum(r["max_score_episodes"] for r in done),
        "final_at_700": rate(sum(r["final_score"] >= 700 for r in done), count),
        "final_scores": [r.get("final_score") for r in rows],
        "inference": export_stats(records),
        "metrics": {},
    }
    for field in FIELDS:
        v = [x[field] for x in done if x.get(field) is not None]
        if v:
            summary["metrics"][field] = describe(v)
    if phase == "confirm":
        summary["thresholds"] = threshold_table(records)
        summary["training_log"] = {
            str(k): survival([log_crossing(r, k) for r in records])
            for k in P["thresholds"]
        }
        summary["curve"] = learning_curve(records)
    if phase == "thermal" and done:
        summary.update(
            steady_series=[r.get("steady_sps") for r in rows],
            peak_thermal_state=max(
                (r["max_thermal_state"] for r in done if "max_thermal_state" in r),
                default=None,
            ),
            median_sensor_changes=median(r.get("sensor_changes", 0) for r in done),
        )
        if len(done) == count:
            summary.update(
                last3_over_first3=median(x["steady_sps"] for x in done[-3:])
                / median(x["steady_sps"] for x in done[:3]),
                interprocess_gaps_s=[
                    (b["launch_ns"] - a["exit_ns"]) * 1e-9
                    for a, b in zip(records, records[1:])
                ],
            )
    return summary


def process(folder, engine, checks, rescored=None):
    trials = []
    checkpoints = []
    records = {}
    report = {"verification": checks, "tuning": read(folder / "selection.json")}
    for phase in PHASES:
        block = {}
        for i, j in enumerate(read(folder / phase / "plan.json")["jobs"]):
            r = (
                rescored[j["id"]]
                if rescored
                else read(folder / phase / j["id"] / "run.json")
            )
            x = measurements(r, folder)
            x["position"] = i + 1
            trials.append(x)
            for c in r["checkpoints"]:
                checkpoints.append(
                    dict(
                        engine=engine,
                        phase=phase,
                        arm=j["arm"],
                        config=j["config_name"],
                        training_seed=j["seed"],
                        **{
                            k: c.get(k)
                            for k in (
                                "seed",
                                "steps",
                                "ceiling",
                                "train_s",
                                "verified_s",
                                "evaluation_s",
                                "export_s",
                                "episodes",
                                "score",
                                "score_sd",
                                "truncated",
                                "minimum",
                                "maximum",
                                "max_score_episodes",
                                "frames",
                                "decisions",
                                "sha256",
                                "episode_sha256",
                            )
                        },
                    )
                )
            block.setdefault(j["arm"], []).append((r, x))
        if phase not in ("confirm", "thermal"):
            continue
        report[phase] = {}
        for key in TRACKS:
            pairs = sorted(block[key], key=lambda z: z[1]["seed"])
            recs, rows = map(list, zip(*pairs))
            if phase == "confirm":
                records[key] = recs
            report[phase][key] = summarize(recs, rows, phase)
    return trials, checkpoints, records, report


def analyze(args):
    check_sources()
    if not args.metal and not args.cuda:
        args.metal = RAW / "metal"
    report = {
        "bootstrap_replicates": P["bootstrap_count"],
        "bootstrap_seed": P["bootstrap_seed"],
        "paired": {},
        "qualification": {},
    }
    all_trials = []
    all_evals = []
    groups = {}
    failures = []
    for engine in ("metal", "cuda"):
        folder = getattr(args, engine)
        if not folder:
            failures.append("Missing " + engine + " training session")
            continue
        checks = session(folder, engine)
        audit = supplemental(folder, engine)
        if not audit["canonical"] or audit["sampler"]["failures"]:
            failures.append(engine + " canonical reference or action check failed")
        for section in checks.values():
            for label in section["failures"]:
                failures.append(
                    f"{engine} incomplete run or failed inference check ({label})"
                )
        rescoring = getattr(args, engine + "_rescore")
        rescored = None
        if rescoring:
            replay, rescored = rescore.validate(folder, rescoring, engine)
            report["qualification"][engine] = replay
            if (
                not replay["selection_identical"]
                or replay["batch_pass"] != replay["complete"]
            ):
                failures.append(engine + " rescoring gate failed")
            if replay["identical"] != replay["checkpoints"]:
                failures.append(
                    engine + " common CPU episodes differ from live verification"
                )
                # Preserve the actual on-host measurements and all differences.
                # A replay has no live verification timestamp.
                rescored = None
        else:
            failures.append(engine + " common CPU replay missing")
        trials, evals, records, data = process(folder, engine, checks, rescored)
        all_trials += trials
        all_evals += evals
        groups[engine] = records
        data["supplemental"] = audit
        report[engine] = data
    if args.metal and args.cuda:
        if not joint_gate(args.metal, args.cuda):
            failures.append("Cross-host environment signatures differ")
        if len(report["qualification"]) == 2:
            for field in ("shard", "original"):
                if (
                    report["qualification"]["cuda"][field]
                    != report["qualification"]["metal"][field]
                ):
                    failures.append("Different CPU evaluator binaries")
        if not failures:
            for arm in TRACKS:
                if arm == "A":
                    diag = [
                        read(p / "diagnostic/update.json")
                        if (p / "diagnostic/update.json").is_file()
                        else read(RAW / "diagnostic/metal/update.json")
                        if p.resolve() == (RAW / "metal").resolve()
                        else {}
                        for p in (args.metal, args.cuda)
                    ]
                    if not (
                        all(d.get("pass") and d.get("common_initial") for d in diag)
                        and diag[0]["batch_sha256"] == diag[1]["batch_sha256"]
                        and diag[0]["vectors"]["before"] == diag[1]["vectors"]["before"]
                    ):
                        report["paired"][arm] = {
                            "withheld": "Missing or failed paired update diagnostic"
                        }
                        continue
                report["paired"][arm] = paired(
                    groups["metal"][arm], groups["cuda"][arm]
                )
    report["withheld"] = failures
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "runs.csv", all_trials)
    write_csv(args.out / "checkpoints.csv", all_evals)
    dump(args.out / "summary.json", report)
    from tables import write

    write(report, args.out)
    print("Archived", len(all_trials), "runs and", len(all_evals), "evaluations")
    for line in failures:
        print("Paired comparisons withheld.", line)
    if args.charts:
        from figures import render

        render(report, all_trials, args.charts)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metal", "cuda", "metal-rescore", "cuda-rescore"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "derived")
    parser.add_argument("--charts", type=Path)
    analyze(parser.parse_args())

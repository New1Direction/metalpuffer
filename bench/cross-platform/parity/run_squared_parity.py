#!/usr/bin/env python3
"""Run the Squared parity battery and write a machine-readable report.

Compares the Metal port (examples/puffer_squared.metal) with PufferLib's squared.h compiled unmodified for the host
CPU (reference/squared_ref.c, with glibc's rand_r algorithm, as on Linux). PufferLib has no CUDA Squared: its trainer
steps squared.h on CPU threads, so the reference is the code PufferLib runs. Squared's state has no floating point,
so every compared value must be bit-identical, in every run.

Runs, with fp16 and with fp32 observation buffers:
  lockstep    random, sticky and target-seeking policies, 4,096 envs x 256 steps each
  free        the same, with each side on its own trajectory; any divergence is reported with its first step
  exhaustive  every agent cell x target cell x tick 0-33 x action: 2,468,400 transitions
and one lockstep run of 1,000 envs, which leaves 24 threads of the last threadgroup with nothing to do.

Usage: python3 bench/cross-platform/parity/run_squared_parity.py [--out DIR] [--no-build] [--harness PATH]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_breakout_parity as bp  # noqa: E402  (upstream checks, environment, hashing)

XP, REPO = bp.XP, bp.REPO
SCHEMA_VERSION = 1
POLICIES = ("random", "sticky", "seeker")
ENVS, STEPS = 4096, 256
EXHAUSTIVE_CASES = 121 * 120 * 34 * 5
EXACT, MISMATCH = 0, 1  # the harness's exit statuses; anything else is a setup error


def plan() -> list[dict]:
    runs = []
    for obs in ("fp16", "fp32"):
        for mode in ("lockstep", "free"):
            for policy in POLICIES:
                runs.append({"name": f"{mode}_{policy}_{obs}", "mode": mode,
                             "args": ["--mode", mode, "--policy", policy, "--envs", str(ENVS), "--steps", str(STEPS),
                                      "--obs", obs]})
        runs.append({"name": f"exhaustive_{obs}", "mode": "exhaustive", "args": ["--mode", "exhaustive", "--obs", obs]})
    runs.append({"name": "lockstep_seeker_partial_threadgroup", "mode": "lockstep",
                 "args": ["--mode", "lockstep", "--policy", "seeker", "--envs", "1000", "--steps", "64"]})
    return runs


def check(spec: dict, code: int, report: dict) -> list[str]:
    """Why a run is not exact; empty when it is."""
    result, reasons = report["result"], []
    if code != EXACT or not report.get("ok"):
        reasons.append(f"the harness reported a mismatch (exit {code})")
    if result["exact_transitions"] != result["transitions"]:
        reasons.append(f"{result['transitions'] - result['exact_transitions']} transitions differ")
    fields = sorted(k for k, v in result["mismatch_by_field"].items() if v)
    if fields:
        reasons.append("fields that differ: " + ", ".join(fields))
    if result["reference_invariant_violations"]:
        reasons.append(f"{result['reference_invariant_violations']} reference invariant violations")
    if result["episodes"]["plugin"] != result["episodes"]["reference"]:
        reasons.append("episode counts differ")
    for key in ("mean_return", "mean_length", "mean_perf"):
        if result[key]["plugin"] != result[key]["reference"]:
            reasons.append(f"{key} differs")
    kinds = result["terminal_kinds"]
    if kinds["plugin"] != kinds["reference"]:
        reasons.append("terminal kinds differ")
    for side in ("reference", "plugin"):
        for anomaly in ("unexplained", "missed", "reward_inconsistent"):
            if kinds[side].get(anomaly):
                reasons.append(f"{side}: {kinds[side][anomaly]} {anomaly} terminals")
    if spec["mode"] == "free" and result["first_divergence_step"] is not None:
        reasons.append(f"diverged, first at step {result['first_divergence_step']}")
    if spec["mode"] == "exhaustive" and result["transitions"] != EXHAUSTIVE_CASES:
        reasons.append(f"{result['transitions']} exhaustive cases, not {EXHAUSTIVE_CASES}")
    return reasons


def execute(runs: list[dict], harness: Path, out: Path) -> list[dict]:
    records = []
    for spec in runs:
        start = time.monotonic()
        done = subprocess.run([str(harness), *spec["args"]], cwd=REPO, capture_output=True, text=True)
        seconds = time.monotonic() - start
        if done.returncode not in (EXACT, MISMATCH):
            raise SystemExit(f"{spec['name']}: harness setup error ({done.returncode}): {done.stderr.strip()}")
        report = json.loads(done.stdout)
        report["command"] = " ".join([bp.display_path(harness), *spec["args"]])
        report["wall_seconds"] = round(seconds, 3)
        (out / f"{spec['name']}.json").write_text(json.dumps(report, indent=1) + "\n")
        reasons = check(spec, done.returncode, report)
        result = report["result"]
        records.append({"name": spec["name"], "verdict": "fail" if reasons else "pass", "reasons": reasons,
                        "command": report["command"], "transitions": result["transitions"],
                        "exact_transitions": result["exact_transitions"]})
        print(f"{records[-1]['verdict']:5s} {spec['name']:36s} {seconds:6.1f}s {'; '.join(reasons)}", flush=True)
    return records


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, help="output directory (default results/parity/squared/metal/<utc>-<commit>)")
    ap.add_argument("--harness", type=Path, default=XP / "build" / "squared_parity")
    ap.add_argument("--no-build", action="store_true", help="use the harness already built")
    args = ap.parse_args(argv)

    if not args.no_build:
        bp.run(["make", "-C", str(XP), "parity-squared"])
    upstream = bp.verify_upstream()
    env = bp.environment()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or XP / "results" / "parity" / "squared" / "metal" / f"{stamp}-{(env['metalpuffer_commit'] or 'nogit')[:7]}"
    out.mkdir(parents=True, exist_ok=False)

    records = execute(plan(), args.harness, out)
    summary = {"all_exact": all(r["verdict"] == "pass" for r in records), "runs": len(records),
               "transitions": sum(r["transitions"] for r in records),
               "mismatched_transitions": sum(r["transitions"] - r["exact_transitions"] for r in records)}
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": stamp,
        "backend": "metal",
        "subject": "the Metal port (examples/puffer_squared.metal) vs PufferLib ocean/squared/squared.h compiled "
                   "unmodified for the host CPU, with glibc's rand_r",
        "status": {"reference_parity": "the reference is the code PufferLib runs: it steps squared.h on the CPU",
                   "cuda_parity": "not applicable: PufferLib has no CUDA Squared"},
        "upstream": upstream,
        "environment": env,
        "expectation": "every compared value bit-identical in every run (Squared's state has no floating point)",
        "summary": summary,
        "runs": records,
    }
    (out / "parity_report.json").write_text(json.dumps(report, indent=1) + "\n")
    sums = [f"{bp.sha256(p)}  {p.name}" for p in sorted(out.iterdir()) if p.name != "SHA256SUMS"]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(json.dumps(summary, indent=1))
    print(f"report: {bp.display_path(out)}/parity_report.json")
    failed = [r["name"] for r in records if r["verdict"] == "fail"]
    if failed:
        raise SystemExit(f"runs that are not exact: {failed}")


if __name__ == "__main__":
    main()

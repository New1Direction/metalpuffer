#!/usr/bin/env python3
"""Run the Breakout parity battery and write a machine-readable report.

Backends, each compared with PufferLib's verbatim breakout.cu compiled for the host CPU (reference/breakout_ref.c):
  metal     the Metal port (examples/puffer_breakout.metal) as MetalPuffer compiles it. Provisional parity: it
            shows the port computes what the pinned CUDA source computes under the host's floating-point
            environment, not what an NVIDIA GPU computes.
  cuda      PufferLib's own breakout.cu on an NVIDIA GPU (cuda/build_parity.sh builds the binaries).
  cuda-emu  the CUDA harness on the host emulation of the CUDA runtime; a test of the tooling only.

Runs, all from the same initial states (env i seeds its RNG with i + 1, as upstream does):
  trig            accuracy of Metal's sin/cos and the host libm on every angle Breakout uses
  lockstep        both step from identical states each step (Metal is re-synced from the reference)
  edge            adversarial states: brick corners, walls, paddle edges, lost balls, last bricks, random
  free            both run their own trajectories; first divergence, then statistical equivalence
"matched" runs give the reference the device's sin/cos values (and on Metal flush subnormals to zero, as Apple
GPUs do; CUDA keeps them). They test that the logic is the same. "natural" runs change nothing and measure the
real numeric differences.
On CUDA (BENCHMARK_PLAN.md amendment 8) no host build of the reference fuses multiply-adds where nvcc does, so the
matched runs that must be exact or never diverge run unfused on both sides: the "unfused" build, compiled with
nvcc -fmad=false and linked with the strict reference. The matched runs of the build PufferLib trains with then
check only that no integer field, brick, reward or terminal flag differs; their float differences are reported.

Usage: python3 bench/cross-platform/parity/run_breakout_parity.py [--backend metal|cuda|cuda-emu] [--quick]
           [--out DIR] [--bin-dir DIR] [--no-build]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
XP = HERE.parent
REPO = XP.parent.parent
sys.path.insert(0, str(XP / "analysis"))

import stats  # noqa: E402  (bench/cross-platform/analysis/stats.py)

SCHEMA_VERSION = 1
POLICIES = ("random", "sticky", "tracker", "mixed")
# Declared before any run: the port is statistically equivalent on a metric when both one-sided tests reject a
# difference of 2% of the reference mean (Welch TOST, alpha 0.05, Holm-adjusted across every equivalence test).
EQUIV_REL_MARGIN = 0.02
ALPHA = 0.05
MIN_EPISODES_FOR_EPISODE_TEST = 1000
# Env-only throughput (BENCHMARK_PLAN.md section 8): 4,096 envs, random actions, no policy, one untimed warm-up
# block, then the median of 5 timed blocks of SPEED_STEPS steps each, in the trainer's observation format.
SPEED_STEPS = 4096
SPEED_REPEATS = 5


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd: list[str], cwd: Path = REPO, ok: tuple[int, ...] = (0,)) -> str:
    done = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if done.returncode not in ok:
        raise SystemExit(f"command failed ({done.returncode}): {' '.join(cmd)}\n{done.stdout}\n{done.stderr}")
    return done.stdout


def text_or_none(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def verify_upstream() -> dict:
    """Check every vendored upstream file against reference/MANIFEST.sha256."""
    manifest = XP / "reference" / "MANIFEST.sha256"
    meta, files = {}, []
    for line in manifest.read_text().splitlines():
        if line.startswith("#"):
            key, _, value = line[1:].strip().partition(":")
            if value:
                meta[key.strip()] = value.strip()
            continue
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        path = XP / "reference" / "pufferlib" / name.strip()
        actual = sha256(path) if path.exists() else None
        files.append({"file": name.strip(), "sha256": digest, "matches": actual == digest})
    if not all(f["matches"] for f in files):
        bad = [f["file"] for f in files if not f["matches"]]
        raise SystemExit(f"vendored upstream files differ from MANIFEST.sha256: {bad}")
    return {"manifest": meta, "files": files}


def environment() -> dict:
    head = text_or_none(["git", "-C", str(REPO), "rev-parse", "HEAD"])
    dirty = text_or_none(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"])
    return {
        "metalpuffer_commit": head,
        "tracked_files_modified": bool(dirty),
        "os": text_or_none(["sw_vers", "-productVersion"]),
        "os_build": text_or_none(["sw_vers", "-buildVersion"]),
        "machine": platform.machine(),
        "cpu": text_or_none(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "memory_bytes": int(text_or_none(["sysctl", "-n", "hw.memsize"]) or 0),
        "clang": (text_or_none(["clang", "--version"]) or "").splitlines()[0:1],
        "python": platform.python_version(),
        "metal_compile_options": "MTLMathModeSafe, MTLMathFloatingPointFunctionsPrecise (GpuMetalPlugin::load)",
        "reference_builds": {
            "fma": "clang -O2 -ffp-contract=fast (contracts a*b+c into FMA, as nvcc and the Metal compiler may)",
            "strict": "clang -O2 -ffp-contract=off",
        },
    }


# What differs between backends: binaries, how a run is matched, which observation formats exist and which
# reference build the matched runs are expected to equal exactly.
BACKENDS = {
    "metal": {"binary": "breakout_parity_{build}", "trig": "trig_check", "matched": ["--trig-sub", "--ref-ftz"],
              "obs": ["fp16", "fp32"], "primary": "fma", "builds": ["fma", "strict"]},
    "cuda": {"binary": "breakout_parity_cuda_{build}", "trig": "trig_check_cuda", "matched": ["--trig-sub"],
             "obs": [None], "primary": "fma", "builds": ["fma", "strict"], "logic": "unfused"},
    "cuda-emu": {"binary": "breakout_parity_cuda_emu_{build}", "trig": None, "matched": ["--trig-sub"],
                 "obs": [None], "primary": "strict", "builds": ["strict"]},
}


def matched_runs(name: str, expect: str, args: list, primary: str, logic: str | None) -> list[dict]:
    """A matched run declared to be 'exact' or to 'never_diverge'. A backend with a logic build (amendment 8: CUDA,
    unfused on both sides) moves that expectation to a twin of the run built that way; the run of the primary
    build, the one PufferLib trains with, then checks only section 3's second condition ('no_discrete') or, when
    free-running, is measured."""
    if logic is None:
        return [{"name": name, "build": primary, "expect": expect, "args": args}]
    fused_expect = "no_discrete" if expect == "exact" else "measure"
    return [{"name": name, "build": primary, "expect": fused_expect, "args": args},
            {"name": name.replace("_matched_", "_matched_unfused_"), "build": logic, "expect": expect,
             "args": list(args)}]


def plan(backend: str, quick: bool) -> list[dict]:
    """Every harness invocation, in order. expect='exact' runs must match bit for bit; 'no_discrete' runs may
    differ in float fields only."""
    cfg = BACKENDS[backend]
    envs = 4096
    lock_steps, free_steps, edge_cases = (256, 512, 2048) if quick else (2048, 4096, 8192)
    matched, primary, logic = cfg["matched"], cfg["primary"], cfg.get("logic")
    runs: list[dict] = []
    for obs in cfg["obs"]:
        suffix, obs_args = (f"_{obs}", ["--obs", obs]) if obs else ("", [])
        for pol in POLICIES:
            runs += matched_runs(f"lockstep_matched_{pol}{suffix}", "exact",
                                 ["--mode", "lockstep", "--envs", envs, "--steps", lock_steps, "--policy", pol,
                                  *obs_args, *matched], primary, logic)
    for pol in POLICIES:
        runs.append({"name": f"lockstep_natural_{pol}", "build": primary, "expect": "measure",
                     "args": ["--mode", "lockstep", "--envs", envs, "--steps", lock_steps, "--policy", pol]})
    if "--ref-ftz" in matched:
        runs.append({"name": "lockstep_trig_only_mixed", "build": primary, "expect": "measure",
                     "args": ["--mode", "lockstep", "--envs", envs, "--steps", lock_steps, "--policy", "mixed",
                              "--trig-sub"]})
    for build in cfg["builds"]:
        if build != primary:
            runs.append({"name": f"lockstep_matched_{build}_ref_mixed", "build": build, "expect": "measure",
                         "args": ["--mode", "lockstep", "--envs", envs, "--steps", max(256, lock_steps // 4),
                                  "--policy", "mixed", *matched]})
    for steps in (3, 16):
        runs += matched_runs(f"edge_matched_{steps}step", "exact",
                             ["--mode", "edge", "--envs", envs, "--edge-cases", edge_cases, "--edge-steps", steps,
                              *matched], primary, logic)
    runs.append({"name": "edge_natural_3step", "build": primary, "expect": "measure",
                 "args": ["--mode", "edge", "--envs", envs, "--edge-cases", edge_cases, "--edge-steps", 3]})
    for pol in POLICIES:
        runs += matched_runs(f"free_matched_{pol}", "never_diverge",
                             ["--mode", "free", "--envs", envs, "--steps", free_steps, "--policy", pol, *matched],
                             primary, logic)
        runs.append({"name": f"free_natural_{pol}", "build": primary, "expect": "equivalent", "csv": True,
                     "args": ["--mode", "free", "--envs", envs, "--steps", free_steps, "--policy", pol]})
    trainer_obs = ["--obs", cfg["obs"][0]] if cfg["obs"][0] else []
    runs.append({"name": "speed_env_only", "build": primary, "expect": "speed",
                 "args": ["--mode", "speed", "--envs", envs, "--steps", 512 if quick else SPEED_STEPS,
                          "--repeats", SPEED_REPEATS, *trainer_obs]})
    for r in runs:
        r["args"] = [str(a) for a in r["args"]]
    return runs


DISCRETE = "an integer field, a brick, the reward or the terminal flag"


def transition_tallies(result: dict) -> list[dict]:
    """A lockstep run's step tally, or an edge run's tally for each kind of state."""
    return [result["steps"]] if "steps" in result else [v for v in result.values() if isinstance(v, dict)]


def check_run(spec: dict, result: dict) -> tuple[str, list[str]]:
    """Apply the run's declared expectation. Returns (verdict, reasons)."""
    reasons = []
    if spec["expect"] == "exact":
        for t in transition_tallies(result):
            if t["exact"] != t["transitions"]:
                reasons.append(f"{t['transitions'] - t['exact']} of {t['transitions']} transitions not exact")
        if "initial" in result and result["initial"]["exact"] != result["initial"]["transitions"]:
            reasons.append("initial states differ")
    elif spec["expect"] == "no_discrete":
        for t in transition_tallies(result):
            if t["discrete"]:
                reasons.append(f"{t['discrete']} of {t['transitions']} transitions differ in {DISCRETE}")
        if "initial" in result and result["initial"]["discrete"]:
            reasons.append(f"initial states differ in {DISCRETE}")
    elif spec["expect"] == "never_diverge":
        if result["envs_never_diverged"] != result["envs"]:
            reasons.append(f"{result['envs'] - result['envs_never_diverged']} envs diverged")
        if result["reference_episodes"] != result["impl_episodes"]:
            reasons.append("episode counts differ")
    if spec["expect"] in ("exact", "no_discrete", "never_diverge") and result.get("trig_override_misses", 0):
        reasons.append(f"{result['trig_override_misses']} sin/cos calls had no Metal value")
    if spec["expect"] == "speed" and not result["replay_identical"]:
        reasons.append("the timed blocks did not end where a step-by-step replay of the same actions ends")
    if spec["expect"] in ("measure", "equivalent"):
        return "measured", reasons
    return ("pass" if not reasons else "fail"), reasons


def read_columns(path: Path) -> dict[str, list[float]]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    cols: dict[str, list[float]] = {}
    for row in rows:
        for key, value in row.items():
            if value != "":
                cols.setdefault(key, []).append(float(value))
    return cols


VERDICTS = ("identical", "equivalent", "different", "inconclusive", "not_tested")


def classify(test: dict) -> str:
    """identical: the two samples are the same multiset. equivalent: Holm-adjusted TOST within the margin.
    different: Holm-adjusted Welch test rejects equal means. inconclusive: neither, so more data is needed."""
    if "identical_constant" in test:
        return "identical" if test["identical_constant"] else "different"
    if test.get("identical_samples"):
        return "identical"
    if not test.get("tost"):
        return "not_tested"
    if test["equivalent"]:
        return "equivalent"
    return "different" if test["welch_p_holm"] < ALPHA else "inconclusive"


def equivalence(name: str, metric: str, ref: list[float], impl: list[float], n_boot: int = 5000) -> dict:
    """The equivalence tests of one metric. Only the Welch tests decide its verdict (classify); KS, Mann-Whitney and
    the bootstrap interval (n_boot resamples) describe it."""
    ref_mean = stats.describe(ref)["mean"]
    margin = EQUIV_REL_MARGIN * abs(ref_mean)
    out = {"run": name, "metric": metric, "reference": stats.describe(ref), "impl": stats.describe(impl),
           "margin": margin, "margin_rule": f"+-{EQUIV_REL_MARGIN:.0%} of the reference mean",
           "identical_samples": sorted(ref) == sorted(impl)}
    if margin == 0.0:
        out["tost"] = None
        out["note"] = "reference mean is 0; no relative margin"
        return out
    out["tost"] = stats.tost_welch(ref, impl, -margin, margin, alpha=ALPHA)
    out["welch"] = stats.welch_t(ref, impl)
    out["ks"] = stats.ks_2samp(ref, impl)
    out["mann_whitney"] = stats.mann_whitney(ref, impl)
    out["diff_ci95_bootstrap"] = stats.bootstrap_diff_ci(ref, impl, n_boot=n_boot, seed=7)
    return out


def analyse_free(name: str, run_dir: Path) -> list[dict]:
    tests = []
    env = read_columns(run_dir / f"{name}.env.csv")
    for metric in ("reward", "terminals", "lives_lost", "paddle_steps"):
        ref, impl = env[f"ref_{metric}"], env[f"impl_{metric}"]
        if stats.describe(ref)["sd"] == 0.0 and stats.describe(impl)["sd"] == 0.0:
            tests.append({"run": name, "metric": f"per_env_{metric}", "identical_constant": ref[0] == impl[0],
                          "value": ref[0], "tost": None})
            continue
        tests.append(equivalence(name, f"per_env_{metric}", ref, impl))
    with gzip.open(run_dir / f"{name}.episodes.csv.gz", "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    for metric in ("score", "frames"):
        ref = [float(r[metric]) for r in rows if r["impl"] == "reference"]
        impl = [float(r[metric]) for r in rows if r["impl"] != "reference"]
        if min(len(ref), len(impl)) < MIN_EPISODES_FOR_EPISODE_TEST:
            tests.append({"run": name, "metric": f"episode_{metric}", "tost": None,
                          "note": f"{len(ref)} reference and {len(impl)} implementation episodes; fewer than "
                                  f"{MIN_EPISODES_FOR_EPISODE_TEST}, so per-episode tests are not run"})
            continue
        tests.append(equivalence(name, f"episode_{metric}", ref, impl))
    return tests


def gzip_file(path: Path) -> Path:
    target = path.with_suffix(path.suffix + ".gz")
    with open(path, "rb") as src, gzip.GzipFile(target, "wb", mtime=0) as dst:
        shutil.copyfileobj(src, dst)
    path.unlink()
    return target


def execute(runs: list[dict], out: Path, bin_dir: Path, backend: str) -> list[dict]:
    records = []
    for spec in runs:
        binary = bin_dir / BACKENDS[backend]["binary"].format(build=spec["build"])
        cmd = [str(binary), *spec["args"]]
        if spec.get("csv"):
            cmd += ["--env-csv", str(out / f"{spec['name']}.env.csv"),
                    "--episodes-csv", str(out / f"{spec['name']}.episodes.csv")]
        start = time.monotonic()
        doc = json.loads(run(cmd, ok=(0, 1) if spec["expect"] == "speed" else (0,)))  # 1: replay check failed
        seconds = time.monotonic() - start
        if spec.get("csv"):
            gzip_file(out / f"{spec['name']}.episodes.csv")
        verdict, reasons = check_run(spec, doc["result"])
        doc["command"] = " ".join([display_path(binary), *spec["args"]])
        doc["wall_seconds"] = round(seconds, 3)
        (out / f"{spec['name']}.json").write_text(json.dumps(doc, indent=1) + "\n")
        records.append({"name": spec["name"], "expect": spec["expect"], "verdict": verdict, "reasons": reasons,
                        "command": doc["command"], "result": doc["result"]})
        print(f"{verdict:8s} {spec['name']:40s} {seconds:6.1f}s {'; '.join(reasons)}", flush=True)
    return records


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def summarise(records: list[dict], tests: list[dict]) -> dict:
    exact_runs = [r for r in records if r["expect"] in ("exact", "never_diverge")]
    lock_nat = [r for r in records if r["name"].startswith("lockstep_natural_")]
    transitions = lambda rs: sum(r["result"]["steps"]["transitions"] for r in rs)  # noqa: E731
    # Only the runs expected to match exactly: the strict-reference run is under matched inputs but is measured
    matched_lock = [r for r in records if r["name"].startswith("lockstep_matched_") and r["expect"] == "exact"]
    free_matched = [r for r in records if r["name"].startswith("free_matched_") and r["expect"] == "never_diverge"]
    # Amendment 8: on CUDA the matched runs of the build PufferLib trains with gate only discrete mismatches
    no_discrete = [r for r in records if r["expect"] == "no_discrete"]
    tost_tests = [t for t in tests if t.get("tost")]
    adjusted = stats.holm([t["tost"]["p"] for t in tost_tests]) if tost_tests else []
    welch_adjusted = stats.holm([t["welch"]["p"] for t in tost_tests]) if tost_tests else []
    for t, p, pw in zip(tost_tests, adjusted, welch_adjusted):
        t["tost_p_holm"], t["welch_p_holm"] = p, pw
        t["equivalent"] = p < ALPHA
    for t in tests:
        t["verdict"] = classify(t)
    return {
        "matched_all_exact": all(r["verdict"] == "pass" for r in exact_runs),
        "matched_no_discrete": all(r["verdict"] == "pass" for r in no_discrete),
        "matched_lockstep_transitions": transitions(matched_lock),
        "matched_free_transitions": sum(r["result"]["envs"] * r["result"]["steps"] for r in free_matched),
        "natural_lockstep_transitions": transitions(lock_nat),
        "natural_lockstep_discrete_mismatches": sum(r["result"]["steps"]["discrete"] for r in lock_nat),
        "natural_lockstep_float_only": sum(r["result"]["steps"]["float_only"] for r in lock_nat),
        "natural_lockstep_subnormal_inputs": sum(r["result"]["steps"]["subnormal_inputs"] for r in lock_nat),
        "equivalence_tests": len(tost_tests),
        "equivalence_verdicts": {v: sum(1 for t in tests if t["verdict"] == v) for v in VERDICTS},
        "env_only": env_only(records),
    }


def env_only(records: list[dict]) -> dict | None:
    """The env-only throughput run's figures; valid only when its replay check passed."""
    speed = next((r for r in records if r["expect"] == "speed"), None)
    if speed is None:
        return None
    result = speed["result"]
    return {"valid": speed["verdict"] == "pass", "median_transitions_per_s": result["median_transitions_per_s"],
            "median_frames_per_s": result["median_frames_per_s"], "transitions_per_s": result["transitions_per_s"],
            "submission": result["submission"], "steps_per_block": result["steps_per_block"],
            "repeats": result["repeats"], "replay_identical": result["replay_identical"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="metal")
    ap.add_argument("--quick", action="store_true", help="smaller runs (about 8x fewer transitions)")
    ap.add_argument("--out", type=Path, help="output directory (default results/parity/breakout/<backend>/<utc>-<commit>)")
    ap.add_argument("--bin-dir", type=Path, default=XP / "build", help="where the harness binaries are")
    ap.add_argument("--no-build", action="store_true", help="use the binaries already built")
    args = ap.parse_args()
    cfg = BACKENDS[args.backend]

    if not args.no_build:
        targets = {"metal": ["all", "test-ref"], "cuda-emu": ["cuda-emu", "test-ref"], "cuda": ["test-ref"]}
        run(["make", "-C", str(XP), *targets[args.backend]])
    upstream = verify_upstream()
    env = environment()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}-{(env['metalpuffer_commit'] or 'nogit')[:7]}"
    out = args.out or XP / "results" / "parity" / "breakout" / args.backend / run_id
    out.mkdir(parents=True, exist_ok=False)

    trig = None
    if cfg["trig"]:
        trig_cmd = [str(args.bin_dir / cfg["trig"]), "--samples", str(1 << 20 if args.quick else 1 << 24)]
        trig = json.loads(run(trig_cmd))
        (out / "trig_check.json").write_text(json.dumps(trig, indent=1) + "\n")
        kind = "cuda" if args.backend == "cuda" else "metal"
        print(f"measured trig_check: sin {trig[kind + '_sin']}, cos {trig[kind + '_cos']}", flush=True)

    records = execute(plan(args.backend, args.quick), out, args.bin_dir, args.backend)
    tests = []
    for r in records:
        if r["expect"] == "equivalent":
            tests += analyse_free(r["name"], out)
    summary = summarise(records, tests)
    subject = {"metal": "the Metal port (examples/puffer_breakout.metal)",
               "cuda": "PufferLib's breakout.cu on an NVIDIA GPU",
               "cuda-emu": "PufferLib's breakout.cu on the host emulation of the CUDA runtime (a tooling test)"}
    status = {
        "metal": {"reference_parity": "provisional: Metal port vs the verbatim CUDA source compiled for the host CPU",
                  "cuda_parity": "pending: requires an NVIDIA GPU (bench/cross-platform/run_cuda.sh)"},
        "cuda": {"cuda_parity": "measured on the device named in each run"},
        "cuda-emu": {"note": "tests the CUDA tooling on the CPU; says nothing about any GPU"},
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": stamp,
        "backend": args.backend,
        "subject": subject[args.backend] + " vs PufferLib ocean/breakout/breakout.cu compiled for the host CPU",
        "status": status[args.backend],
        "upstream": upstream,
        "environment": env,
        "declared": {"equivalence_margin": f"+-{EQUIV_REL_MARGIN:.0%} of the reference mean", "alpha": ALPHA,
                     "multiple_comparisons": "Holm across all equivalence tests",
                     "min_episodes_for_episode_tests": MIN_EPISODES_FOR_EPISODE_TEST,
                     "matched_means": " ".join(cfg["matched"])},
        "quick": args.quick,
        "summary": summary,
        "trig_check": trig,
        "runs": [{k: r[k] for k in ("name", "expect", "verdict", "reasons", "command")} for r in records],
        "equivalence": tests,
    }
    (out / "parity_report.json").write_text(json.dumps(report, indent=1) + "\n")
    sums = [f"{sha256(p)}  {p.name}" for p in sorted(out.iterdir()) if p.name != "SHA256SUMS"]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(json.dumps(summary, indent=1))
    print(f"report: {display_path(out)}/parity_report.json")
    # A failed speed run invalidates only its own figure (env_only.valid), not the parity verdicts.
    failed = [r["name"] for r in records if r["verdict"] == "fail" and r["expect"] != "speed"]
    if failed:
        raise SystemExit(f"runs that failed their declared expectation: {failed}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run the Admiral parity battery and write a machine-readable report.

Backends, each compared with PufferLib's verbatim admiral.cu compiled for the host CPU (reference/admiral_ref.*):
  metal      the Metal port (examples/puffer_admiral.metal) on this Mac's GPU (parity/admiral_parity.mm)
  cuda       PufferLib's own admiral.cu on an NVIDIA GPU (cuda/build_admiral_parity.sh builds the binaries)
  metal-cpu  the Metal port compiled as C++ and run on the CPU: a test of its logic and arithmetic order only
  cuda-emu   the CUDA harness on the host emulation of the CUDA runtime: a test of the tooling only

Runs, all from the same initial states (puf_vec_create's: game g seeds its generator with g):
  lockstep  both step from identical states every step (the implementation is re-synced from the reference); one
            pair of runs starts every ship at a wall (--scenario edges), a rule natural play rarely reaches, and one
            pair starts the shared curriculum at its last levels (--mastered-level), which play rarely reaches either
  free      both run their own trajectories; where each game first diverges, and episode statistics
  self-test the comparison must report a deliberate one-ulp corruption, and the speed check a skipped action slice
  speed     env-only throughput, with a replay check (BENCHMARK_PLAN.md section 8)
"matched" runs give the reference the device's value of every sinf, cosf, hypotf, asinf, sqrtf, fmodf and remainderf
call (and on Metal flush subnormals to zero, as Apple GPUs do; CUDA keeps them). They test that the logic is the
same. "natural" runs change nothing and measure the real numeric differences.

The curriculum is shared by every game (admiral.cu's d_curriculum). Free-running statistics are like-for-like only
while its mastered level stays put; each free run reports whether it moved (purposeful play moves it).

Usage: python3 bench/cross-platform/parity/run_admiral_parity.py [--backend metal|cuda|metal-cpu|cuda-emu]
           [--quick] [--out DIR] [--bin-dir DIR] [--harness PATH] [--no-build] [--skip-speed REASON] [--dry-run]
--skip-speed leaves out both speed runs and records why, for a machine busy with other work: its figure would not
measure the env.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_breakout_parity as bp  # noqa: E402  (upstream checks, environment, hashing, equivalence tests)

XP, REPO = bp.XP, bp.REPO
SCHEMA_VERSION = 1
POLICIES = ("random", "sticky", "purposeful")
# Mastered levels 19 and 20 of upstream's 20 (admiral.h's CURRICULUM): there its GPU env assigns levels differently
# from its CPU env (admiral.cu:101-107 and 666-673 against admiral.h:149-155 and 452-457).
LAST_LEVELS = (19, 20)
PORT = REPO / "examples" / "puffer_admiral.metal"
# The port's contraction barrier, and the same line without it (a measured run on Metal; see plan()).
BARRIER = "#define ADM_R(x) adm_round((x), cfg.fp_barrier)\n"
NO_BARRIER = "#define ADM_R(x) (x)\n"
EPISODE_METRICS = ("ticks", "kills", "return_team0", "return_team1", "damage")
# Admiral's episodes are short, so a free run has tens of thousands per side, and a pure-Python bootstrap of 5000
# resamples (Breakout's) would take minutes per metric. The interval only describes a test (bp.classify decides with
# the Welch tests), so Admiral's uses fewer resamples.
BOOTSTRAP_RESAMPLES = 1000
STRICT_EXPECTATIONS = ("exact", "trajectory_exact", "never_diverge", "trajectory_never_diverge", "detects",
                       "replay_fails")

# Per backend: the binary of each build; how a run is matched; the build that must match exactly when matched
# (exact); the build that runs the env as the trainer compiles it (trainer_build, for natural free runs and speed:
# on CUDA, nvcc's default contraction, against the contracted reference); what natural runs are expected to show;
# and the run sizes (full, quick). The CPU backends run smaller: they test logic, not speed. Natural free runs are
# shorter than matched ones: they keep every episode for the equivalence tests, and Admiral's episodes are short
# (about 35,000 per side in 256 steps of 2,048 games).
BACKENDS = {
    "metal": {"binary": "admiral_parity_{build}", "matched": ["--math-sub", "--ref-ftz"], "exact": "strict",
              "trainer_build": "strict", "other_builds": ["fma"], "natural": "measure", "free_natural": "measure",
              "agents": (4096, 4096), "lock": (512, 128), "free": (1024, 256), "free_natural_steps": (256, 64),
              "speed": (2048, 256), "make": "admiral-metal"},
    "cuda": {"binary": "admiral_parity_cuda_{build}", "matched": ["--math-sub"], "exact": "nofmad",
             "trainer_build": "fma", "other_builds": ["strict", "fma"], "natural": "measure", "free_natural": "measure",
             "agents": (4096, 4096), "lock": (512, 128), "free": (1024, 256), "free_natural_steps": (256, 64),
             "speed": (2048, 256), "make": "admiral"},
    "metal-cpu": {"binary": "admiral_parity_metal_cpu{build}", "matched": ["--math-sub"], "exact": "",
                  "trainer_build": "", "other_builds": ["_fast"], "natural": "trajectory_exact",
                  "free_natural": "trajectory_never_diverge", "agents": (1024, 256), "lock": (128, 32),
                  "free": (256, 64), "free_natural_steps": (256, 64), "speed": (32, 16), "make": "admiral-port-cpu"},
    "cuda-emu": {"binary": "admiral_parity_cuda_emu_{build}", "matched": ["--math-sub"], "exact": "strict",
                 "trainer_build": "strict", "other_builds": [], "natural": "exact", "free_natural": "never_diverge",
                 "agents": (1024, 256), "lock": (128, 32), "free": (256, 64), "free_natural_steps": (256, 64),
                 "speed": (32, 16), "make": "admiral-cuda-emu"},
}


def plan(backend: str, quick: bool) -> list[dict]:
    """Every harness invocation, in order, with its declared expectation."""
    cfg = BACKENDS[backend]
    size = 1 if quick else 0
    agents, lock, free, free_natural, speed = (cfg[k][size] for k in ("agents", "lock", "free", "free_natural_steps",
                                                                      "speed"))
    base = ["--agents", agents]
    exact, matched = cfg["exact"], cfg["matched"]
    runs: list[dict] = []

    def add(name: str, build: str, expect: str, *args: object, **extra: object) -> None:
        runs.append({"name": name, "build": build, "expect": expect, "args": [str(a) for a in args], **extra})

    for pol in POLICIES:
        add(f"lockstep_matched_{pol}", exact, "exact", "--mode", "lockstep", *base, "--steps", lock, "--policy", pol,
            *matched)
    for pol in ("random", "purposeful"):
        add(f"lockstep_matched_edges_{pol}", exact, "exact", "--mode", "lockstep", *base, "--steps", 64, "--policy",
            pol, "--scenario", "edges", *matched)
    for level in LAST_LEVELS:
        add(f"lockstep_matched_mastered_{level}_purposeful", exact, "exact", "--mode", "lockstep", *base, "--steps",
            128, "--policy", "purposeful", "--mastered-level", level, *matched)
    for pol in POLICIES:
        add(f"lockstep_natural_{pol}", exact, cfg["natural"], "--mode", "lockstep", *base, "--steps", lock,
            "--policy", pol)
    add("lockstep_natural_edges_purposeful", exact, cfg["natural"], "--mode", "lockstep", *base, "--steps", 64,
        "--policy", "purposeful", "--scenario", "edges")
    if "--ref-ftz" in matched:
        add("lockstep_math_only_purposeful", exact, "measure", "--mode", "lockstep", *base, "--steps", lock,
            "--policy", "purposeful", "--math-sub")
    for build in cfg["other_builds"]:
        expect = "exact" if backend == "metal-cpu" else "measure"  # metal-cpu's other build only allows contraction
        label = build.strip("_")
        add(f"lockstep_matched_{label}_purposeful", build, expect, "--mode", "lockstep", *base, "--steps", lock,
            "--policy", "purposeful", *matched)
        if backend == "cuda":
            add(f"lockstep_natural_{label}_purposeful", build, "measure", "--mode", "lockstep", *base, "--steps",
                lock, "--policy", "purposeful")
    if backend == "metal":
        add("lockstep_matched_no_fp_barrier_purposeful", exact, "measure", "--mode", "lockstep", *base, "--steps",
            lock, "--policy", "purposeful", *matched, port_edit=(BARRIER, NO_BARRIER))
    for pol in POLICIES:  # only natural runs keep their episodes: matched ones must not diverge at all
        add(f"free_matched_{pol}", exact, "never_diverge", "--mode", "free", *base, "--steps", free, "--policy", pol,
            *matched)
        add(f"free_natural_{pol}", cfg["trainer_build"], cfg["free_natural"], "--mode", "free", *base, "--steps",
            free_natural, "--policy", pol, csv=True)
    add("self_test_lockstep", exact, "detects", "--mode", "lockstep", *base, "--steps", 4, "--policy", "random",
        *matched, "--self-test")
    add("speed_env_only", cfg["trainer_build"], "speed", "--mode", "speed", "--agents", agents, "--steps", speed,
        "--repeats", 5)
    add("speed_self_test", exact, "replay_fails", "--mode", "speed", "--agents", agents, "--steps", 16, "--repeats", 1,
        "--speed-self-test")
    return runs


def is_speed(spec: dict) -> bool:
    return spec["args"][:2] == ["--mode", "speed"]


def planned(backend: str, quick: bool, skip_speed: str | None) -> list[dict]:
    return [spec for spec in plan(backend, quick) if not (skip_speed and is_speed(spec))]


def binary_for(backend: str, spec: dict, bin_dir: Path, harness: Path | None) -> Path:
    return harness or bin_dir / BACKENDS[backend]["binary"].format(build=spec["build"])


def lockstep_reasons(doc: dict, trajectory_only: bool) -> list[str]:
    """Why a lockstep run is not exact (with trajectory_only, ignoring observation-only differences)."""
    result, reasons = doc["result"], []
    for label, tally in (("initial", result["initial"]["games"]), ("steps", result["steps"])):
        if trajectory_only:
            bad = sum(tally[k] for k in ("state_mismatch", "log_mismatch", "reward_mismatch", "terminal_mismatch"))
        else:
            bad = tally["transitions"] - tally["exact"]
        if bad:
            reasons.append(f"{label}: {bad} of {tally['transitions']} transitions differ")
    if not result["initial"]["curriculum_identical"]:
        reasons.append("the initial curricula differ")
    if result["curriculum_steps_differing"]:
        reasons.append(f"the curriculum differed after {result['curriculum_steps_differing']} steps")
    return reasons


def free_reasons(doc: dict, key: str) -> list[str]:
    """Why a free run diverged (key: any_value, or trajectory to ignore observation-only differences)."""
    result, reasons = doc["result"], []
    never, games = result[key]["games_never_diverged"], doc["games"]
    if never != games:
        first = result[key]["first_step"] or {}
        reasons.append(f"{games - never} of {games} games diverged ({key}), the first at step {first.get('min')}")
    if result["curriculum"]["first_divergence_step"] is not None:
        reasons.append(f"the curricula diverged at step {result['curriculum']['first_divergence_step']}")
    if result["reference_episodes"] != result["impl_episodes"]:
        reasons.append("episode statistics differ")
    return reasons


def check(spec: dict, code: int, doc: dict) -> tuple[str, list[str]]:
    """Apply the run's declared expectation. Returns (verdict, reasons)."""
    expect, result = spec["expect"], doc["result"]
    reasons: list[str] = []
    if expect in ("exact", "trajectory_exact"):
        reasons += lockstep_reasons(doc, expect == "trajectory_exact")
    elif expect in ("never_diverge", "trajectory_never_diverge"):
        reasons += free_reasons(doc, "any_value" if expect == "never_diverge" else "trajectory")
    elif expect == "detects":
        first = result.get("first_divergence")
        if not first or (first["step"], first["game"], first["first"]["field"]) != (0, 0, "ships[0].x"):
            reasons.append("the deliberate corruption of game 0 at step 0 was not the first divergence reported")
    elif expect == "speed" and not result["replay_identical"]:
        reasons.append("the timed blocks did not end where a step-by-step replay of the same actions ends")
    elif expect == "replay_fails" and (result["replay_identical"] or code != 1):
        reasons.append("the replay check did not catch a timed path that skipped action slices")
    if expect in STRICT_EXPECTATIONS and doc.get("math_substituted"):
        misses = result.get("math", {}).get("override_misses", 0) + doc["reset_math"]["override_misses"]
        if misses:
            reasons.append(f"{misses} math calls had no device value")
    if expect == "measure":
        return "measured", reasons
    return ("pass" if not reasons else "fail"), reasons


def command(backend: str, spec: dict, out: Path, bin_dir: Path, harness: Path | None) -> list[str]:
    cmd = [str(binary_for(backend, spec, bin_dir, harness)), *spec["args"]]
    if spec.get("csv"):
        cmd += ["--episodes-csv", str(out / f"{spec['name']}.episodes.csv")]
    if spec.get("port_edit"):
        cmd += ["--port", str(out / f"{spec['name']}.metal")]
    cmd += ["--mismatch-log", str(out / f"{spec['name']}.mismatches.jsonl")]
    return cmd


def shown_command(backend: str, spec: dict, bin_dir: Path, harness: Path | None) -> str:
    """A run's command as a record or a dry run shows it: the harness relative to the repository and the run's own
    files under <out>, the record's directory, so that a record holds no path of the machine that made it."""
    cmd = command(backend, spec, Path("<out>"), bin_dir, harness)
    return " ".join([bp.display_path(Path(cmd[0])), *cmd[1:]])


def write_port_edit(spec: dict, out: Path) -> None:
    old, new = spec["port_edit"]
    source = PORT.read_text()
    if source.count(old) != 1:
        raise SystemExit(f"{spec['name']}: the port's barrier line occurs {source.count(old)} times")
    (out / f"{spec['name']}.metal").write_text(source.replace(old, new))


def execute(backend: str, runs: list[dict], out: Path, bin_dir: Path, harness: Path | None) -> list[dict]:
    records = []
    for spec in runs:
        if spec.get("port_edit"):
            write_port_edit(spec, out)
        cmd = command(backend, spec, out, bin_dir, harness)
        start = time.monotonic()
        done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        seconds = time.monotonic() - start
        shown = shown_command(backend, spec, bin_dir, harness)
        record = {"name": spec["name"], "expect": spec["expect"], "command": shown, "wall_seconds": round(seconds, 3)}
        try:
            if done.returncode not in (0, 1):
                raise ValueError(f"exit {done.returncode}: {done.stderr.strip()[-2000:]}")
            doc = json.loads(done.stdout)
            verdict, reasons = check(spec, done.returncode, doc)
        except (ValueError, KeyError, TypeError) as err:  # a crash or a malformed report is an error, not a pass
            doc, verdict, reasons = None, "error", [f"harness failed: {err}"]
        if doc is not None:
            doc["command"], doc["wall_seconds"] = shown, record["wall_seconds"]
            (out / f"{spec['name']}.json").write_text(json.dumps(doc, indent=1) + "\n")
        # A failed run keeps its mismatch log. Other runs' differences are expected, and their JSON summarises them
        # (value groups and the first divergence), so the logs would only make the record larger.
        mismatches = out / f"{spec['name']}.mismatches.jsonl"
        if mismatches.exists() and (mismatches.stat().st_size == 0 or verdict not in ("fail", "error")):
            mismatches.unlink()
        if spec.get("csv") and (out / f"{spec['name']}.episodes.csv").exists():
            bp.gzip_file(out / f"{spec['name']}.episodes.csv")
        records.append({**record, "verdict": verdict, "reasons": reasons, "doc": doc})
        print(f"{verdict:8s} {spec['name']:44s} {seconds:7.1f}s {'; '.join(reasons)}", flush=True)
    return records


def episode_columns(path: Path) -> dict[str, dict[str, list[float]]]:
    with gzip.open(path, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    cols: dict[str, dict[str, list[float]]] = {"reference": {}, "impl": {}}
    for row in rows:
        side = cols["reference" if row["impl"] == "reference" else "impl"]
        for metric in EPISODE_METRICS:
            side.setdefault(metric, []).append(float(row[metric]))
    return cols


def analyse_free(records: list[dict], out: Path) -> list[dict]:
    """Equivalence tests on the episodes of each natural free run that diverged (bp.equivalence: Welch TOST at
    +-2% of the reference mean). Like-for-like only while the curriculum's mastered level stayed put."""
    tests = []
    for r in records:
        path = out / f"{r['name']}.episodes.csv.gz"
        if not r["name"].startswith("free_natural_") or r["doc"] is None or not path.exists():
            continue
        cols = episode_columns(path)
        fixed = r["doc"]["result"]["curriculum"]["fixed_curriculum"]
        for metric in EPISODE_METRICS:
            ref, impl = cols["reference"].get(metric, []), cols["impl"].get(metric, [])
            if min(len(ref), len(impl)) < bp.MIN_EPISODES_FOR_EPISODE_TEST:
                tests.append({"run": r["name"], "metric": f"episode_{metric}", "tost": None, "like_for_like": fixed,
                              "note": f"{len(ref)} and {len(impl)} episodes; too few for a test"})
                continue
            if len(set(ref)) == 1 and len(set(impl)) == 1:  # no variance: the Welch tests are undefined
                tests.append({"run": r["name"], "metric": f"episode_{metric}", "tost": None, "like_for_like": fixed,
                              "identical_constant": ref[0] == impl[0], "value": ref[0]})
                continue
            tests.append({**bp.equivalence(r["name"], f"episode_{metric}", ref, impl, BOOTSTRAP_RESAMPLES),
                          "like_for_like": fixed})
    return tests


def math_summary(records: list[dict]) -> dict:
    """The device's values against the host libm's, summed over the matched lockstep runs of the unmodified port
    (resets included): distinct calls per step, so a value used by many games counts once per step."""
    total: dict[str, dict] = {}
    for r in records:
        doc = r["doc"]
        if (doc is None or not doc.get("math_substituted") or doc["mode"] != "lockstep"
                or not r["name"].startswith("lockstep_") or "no_fp_barrier" in r["name"]):
            continue
        for part in (doc["reset_math"], doc["result"]["math"]):
            for fn, d in part.get("device_vs_host", {}).items():
                t = total.get(fn, {"calls": 0, "differ": 0, "max_ulp": 0})
                total[fn] = {"calls": t["calls"] + d["calls"], "differ": t["differ"] + d["differ"],
                             "max_ulp": max(t["max_ulp"], d["max_ulp"])}
    return total


def summarise(records: list[dict], tests: list[dict], skip_speed: str | None = None) -> dict:
    strict = [r for r in records if r["expect"] in STRICT_EXPECTATIONS]
    done = {r["name"]: r["doc"]["result"] for r in records if r["doc"] is not None}
    tost = [t for t in tests if t.get("tost")]
    for t, p, pw in zip(tost, bp.stats.holm([t["tost"]["p"] for t in tost]) if tost else [],
                        bp.stats.holm([t["welch"]["p"] for t in tost]) if tost else []):
        t["tost_p_holm"], t["welch_p_holm"], t["equivalent"] = p, pw, p < bp.ALPHA
    for t in tests:
        t["verdict"] = bp.classify(t)
    natural = {name: {k: res["steps"][k] for k in ("transitions", "exact", "state_mismatch", "obs_only_mismatch")}
               | {"groups": res["steps"]["groups"]}
               for name, res in done.items() if name.startswith("lockstep_natural_")}
    free = {name: {"games_never_diverged": res["any_value"]["games_never_diverged"],
                   "trajectory_never_diverged": res["trajectory"]["games_never_diverged"],
                   "first_trajectory_divergence_step": res["trajectory"]["first_step"],
                   "fixed_curriculum": res["curriculum"]["fixed_curriculum"],
                   "reference_episodes": res["reference_episodes"], "impl_episodes": res["impl_episodes"]}
            for name, res in done.items() if name.startswith("free_")}
    speed = next((r for r in records if r["expect"] == "speed"), None)
    env_only: dict | None = {"measured": False, "reason": skip_speed} if skip_speed else None
    if speed is not None and speed["doc"] is not None:
        res = speed["doc"]["result"]
        env_only = {"measured": True, "valid": speed["verdict"] == "pass", **{k: res[k] for k in (
            "median_agent_steps_per_s", "median_game_steps_per_s", "agent_steps_per_s", "submission",
            "steps_per_block", "repeats", "replay_identical")}, "device": speed["doc"]["device"]}
    subnormals = {name: res["subnormals"] for name, res in done.items()
                  if name.startswith("lockstep_") and "subnormals" in res}
    return {
        "matched_all_exact": all(r["verdict"] == "pass" for r in strict),
        "failed": [r["name"] for r in records if r["verdict"] in ("fail", "error")],
        "natural_lockstep": natural,
        "free": free,
        "curriculum_moved_in": sorted(n for n, f in free.items() if not f["fixed_curriculum"]),
        "equivalence_verdicts": {v: sum(1 for t in tests if t["verdict"] == v and t["like_for_like"])
                                 for v in bp.VERDICTS},
        "math_device_vs_host": math_summary(records),
        "subnormals": subnormals,
        "env_only": env_only,
    }


SUBJECTS = {
    "metal": "the Metal port (examples/puffer_admiral.metal) on an Apple GPU",
    "cuda": "PufferLib's admiral.cu on an NVIDIA GPU",
    "metal-cpu": "the Metal port compiled as C++ on the CPU (a test of its logic, not of Metal)",
    "cuda-emu": "PufferLib's admiral.cu on the host emulation of the CUDA runtime (a tooling test)",
}


def dry_run(backend: str, quick: bool, bin_dir: Path, harness: Path | None, skip_speed: str | None = None) -> list[str]:
    return [f"{spec['expect']:24s} {shown_command(backend, spec, bin_dir, harness)}"
            for spec in planned(backend, quick, skip_speed)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="metal")
    ap.add_argument("--quick", action="store_true", help="smaller runs")
    ap.add_argument("--out", type=Path, help="output directory (default results/parity/admiral/<backend>/<utc>-<commit>)")
    ap.add_argument("--bin-dir", type=Path, default=XP / "build", help="where the harness binaries are")
    ap.add_argument("--harness", type=Path, help="one binary for every run (tests use a stand-in)")
    ap.add_argument("--no-build", action="store_true", help="use the binaries already built")
    ap.add_argument("--skip-speed", metavar="REASON", help="leave out the speed runs, and record REASON")
    ap.add_argument("--dry-run", action="store_true", help="print every planned command and its expectation")
    args = ap.parse_args(argv)

    if args.dry_run:
        print("\n".join(dry_run(args.backend, args.quick, args.bin_dir, args.harness, args.skip_speed)))
        return 0
    if not args.no_build and args.harness is None:
        bp.run(["make", "-C", str(XP), BACKENDS[args.backend]["make"]])
    upstream = bp.verify_upstream()
    env = bp.environment()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}-{(env['metalpuffer_commit'] or 'nogit')[:7]}"
    out = args.out or XP / "results" / "parity" / "admiral" / args.backend / run_id
    out.mkdir(parents=True, exist_ok=False)

    records = execute(args.backend, planned(args.backend, args.quick, args.skip_speed), out, args.bin_dir,
                      args.harness)
    tests = analyse_free(records, out)
    summary = summarise(records, tests, args.skip_speed)
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": stamp,
        "backend": args.backend,
        "subject": SUBJECTS[args.backend] + " vs PufferLib ocean/admiral/admiral.cu compiled for the host CPU",
        "upstream": upstream,
        "environment": env,
        "declared": {"matched_means": " ".join(BACKENDS[args.backend]["matched"]),
                     "exact_build": BACKENDS[args.backend]["exact"] or "strict",
                     "equivalence_margin": f"+-{bp.EQUIV_REL_MARGIN:.0%} of the reference mean", "alpha": bp.ALPHA,
                     "multiple_comparisons": "Holm across all equivalence tests",
                     "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                     "curriculum": "free-running statistics are like-for-like only while the mastered level stays "
                                   "put; equivalence verdicts count only those runs",
                     "speed": f"not measured ({args.skip_speed})" if args.skip_speed else "measured"},
        "quick": args.quick,
        "summary": summary,
        "runs": [{k: r[k] for k in ("name", "expect", "verdict", "reasons", "command", "wall_seconds")}
                 for r in records],
        "equivalence": tests,
    }
    (out / "parity_report.json").write_text(json.dumps(report, indent=1) + "\n")
    sums = [f"{bp.sha256(p)}  {p.name}" for p in sorted(out.iterdir()) if p.name != "SHA256SUMS"]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(json.dumps({k: summary[k] for k in ("matched_all_exact", "failed", "curriculum_moved_in", "env_only")},
                     indent=1))
    print(f"report: {bp.display_path(out)}/parity_report.json")
    # A failed speed run invalidates only its own figure (env_only.valid), not the parity verdicts.
    return 1 if [n for n in summary["failed"] if not n.startswith("speed_env_only")] else 0


if __name__ == "__main__":
    sys.exit(main())

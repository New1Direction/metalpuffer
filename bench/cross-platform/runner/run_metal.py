"""Runs the Metal side of the benchmark on this Mac (BENCHMARK_PLAN.md).

  python3 bench/cross-platform/runner/run_metal.py --phase tuning        Track B: 24 trials, each evaluated and pruned
  python3 bench/cross-platform/runner/run_metal.py --phase confirmatory  Track A, Track C (defaults, tuned), sustained
  python3 bench/cross-platform/runner/run_metal.py --phase sizes         exploratory (plan amendment 4): Track A at
                                                                         hidden sizes 32 to 256, after confirmatory

Before any run it checks the conditions the plan requires and refuses to start otherwise:
- macOS;
- Low Power Mode off;
- no other metalpuffer process;
- no uncommitted change to tracked files (unless --allow-dirty);
- the binary and the evaluator built.

It keeps the machine awake with caffeinate for as long as it runs. Raw data goes to bench/cross-platform/runs/ (not
committed). Each run directory holds job.json (the job, its exact command, the outside measurements and each
checkpoint's file time, read when the run ended), the engine's log and checkpoints. --resume skips runs that
finished; in the tuning phase it evaluates any finished trial that was not evaluated yet. A run that was interrupted
is moved aside, rerun with the same seed, and both attempts are kept. Each resume is recorded in session.json, with
the code and binaries it ran.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
XP = HERE.parent
REPO = XP.parent.parent
sys.path.insert(0, str(XP))

from runner import envinfo, evaluate, jobs, procs, search  # noqa: E402
from runner.session import (GAP_S, MAX_SWAP_GROWTH, MIN_FREE_DISK, finish_trial, needs_training,  # noqa: E402
                            record_resume, set_aside, summarize, utc_now, write_sums)

RUNS = XP / "runs" / "metal"
BINARY = "./metalpuffer"  # relative to the repository root, the working directory of every run
SHADER_MARKERS = ("Shaders:",)


def preflight(allow_dirty: bool) -> dict:
    if sys.platform != "darwin":
        raise SystemExit("run_metal.py runs on macOS only")
    info = envinfo.macos()
    if envinfo.low_power_mode_off(info["pmset"].get("stdout", "")) is not True:
        raise SystemExit("Low Power Mode is on, or pmset did not report it: turn it off (the plan requires it)")
    others = subprocess.run(["pgrep", "-x", "metalpuffer"], capture_output=True, text=True).stdout.split()
    if others:
        raise SystemExit(f"another metalpuffer is running (pids {' '.join(others)}): the GPU must be idle")
    git = envinfo.git_state(REPO)
    if git["status_porcelain"] and not allow_dirty:
        raise SystemExit("tracked files have uncommitted changes; commit them first (or pass --allow-dirty)")
    for path in (REPO / "metalpuffer", evaluate.EVALUATOR):
        if not path.exists():
            raise SystemExit(f"{path.relative_to(REPO)} is missing: build it first (run_metal.sh does)")
    return {"environment": info, "git": git}


def load_tuned() -> dict:
    path = XP / "configs" / "tuned_metalpuffer.json"
    if not path.exists():
        raise SystemExit("configs/tuned_metalpuffer.json is missing: run --phase tuning, then select_tuned.py --write")
    return json.loads(path.read_text())


def shader_source(log: Path) -> str | None:
    for line in log.read_text(errors="replace").splitlines():
        if any(marker in line for marker in SHADER_MARKERS):
            return line.split("Shaders:", 1)[1].strip()
    return None


def write_session(session_dir: Path, phase: str, job_list: list[jobs.Job], pre: dict) -> None:
    files = {name: XP / "configs" / name for name in ("tracks.json", "search_space.json", "tuned_metalpuffer.json")}
    session = {"phase": phase, "engine": "metalpuffer", "started_utc": utc_now(),
               "binary": {"file": BINARY, "sha256": envinfo.sha256_file(REPO / "metalpuffer")},
               "evaluator_sha256": envinfo.sha256_file(evaluate.EVALUATOR),
               "configs": {n: envinfo.sha256_file(p) for n, p in files.items() if p.exists()},
               "gap_s": GAP_S, "guard": {"max_swap_growth_bytes": MAX_SWAP_GROWTH, "min_free_disk_bytes": MIN_FREE_DISK},
               "order": [j.job_id for j in job_list], **pre}
    (session_dir / "session.json").write_text(json.dumps(session, indent=1))
    shutil.copy2(XP / "configs" / "tracks.json", session_dir / "tracks.json")


def run_job(job: jobs.Job, tracks: dict, session_dir: Path) -> dict:
    run_dir = session_dir / job.job_id
    if run_dir.exists():
        set_aside(run_dir)
    run_dir.mkdir(parents=True)
    cmd = jobs.command(tracks, job, BINARY, run_dir.relative_to(REPO))
    guard = procs.memory_guard(MAX_SWAP_GROWTH, MIN_FREE_DISK, session_dir)
    record = procs.run(cmd, REPO, run_dir / "stdout.log", job.wall_limit_s, guard=guard)
    rec = asdict(record)
    rec["cwd"] = "."  # the repository root; kept relative so nothing records a home directory
    out = {"job": asdict(job), "command": cmd, "record": rec, "shaders": shader_source(run_dir / "stdout.log"),
           # amendment 11: each checkpoint's file time, read on the machine that ran it, before any copy
           evaluate.TIMES_KEY: evaluate.checkpoint_times(run_dir, "metalpuffer", job.job_id)}
    (run_dir / "job.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=("tuning", "confirmatory", "sizes"), required=True)
    parser.add_argument("--session", help="session name (default: phase and UTC time); reuse it with --resume")
    parser.add_argument("--resume", action="store_true", help="skip runs that already finished in this session")
    parser.add_argument("--dry-run", action="store_true", help="print the runs in order and stop")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="evaluation workers")
    args = parser.parse_args()

    tracks, space = jobs.load_tracks(), search.load_space()
    builders = {"tuning": lambda: jobs.tuning_jobs(tracks, space, "metalpuffer"),
                "confirmatory": lambda: jobs.confirmatory_jobs(tracks, "metalpuffer", load_tuned()),
                "sizes": lambda: jobs.sizes_jobs(tracks, "metalpuffer")}
    job_list = builders[args.phase]()
    if args.dry_run:
        for job in job_list:
            print(job.job_id, " ".join(jobs.command(tracks, job, BINARY, Path("<run>"))))
        return 0

    pre = preflight(args.allow_dirty)
    name = args.session or f"{args.phase}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    session_dir = RUNS / name
    if session_dir.exists() and not args.resume:
        raise SystemExit(f"{session_dir.relative_to(REPO)} exists: pass --resume to continue it")
    session_dir.mkdir(parents=True, exist_ok=True)
    if not (session_dir / "session.json").exists():
        write_session(session_dir, args.phase, job_list, pre)
    else:
        record_resume(session_dir, {"git": pre["git"],
                                    "binary_sha256": envinfo.sha256_file(REPO / "metalpuffer"),
                                    "evaluator_sha256": envinfo.sha256_file(evaluate.EVALUATOR)})
    awake = subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())])
    try:
        for i, job in enumerate(job_list):
            run_dir = session_dir / job.job_id
            if needs_training(run_dir):
                if i and job.kind != "sustained":
                    time.sleep(GAP_S)
                out = run_job(job, tracks, session_dir)
                print(f"[{i + 1:3d}/{len(job_list)}] {summarize(job, out)}", flush=True)
            if args.phase == "tuning":
                finish_trial(run_dir, tracks, args.workers)
        write_sums(session_dir)
    finally:
        awake.terminate()
    print(f"session {name} done: {session_dir.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

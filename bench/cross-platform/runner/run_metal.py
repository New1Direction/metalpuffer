"""Runs the Metal side of the benchmark on this Mac (BENCHMARK_PLAN.md).

  python3 bench/cross-platform/runner/run_metal.py --phase tuning        Track B: 24 trials, each evaluated and pruned
  python3 bench/cross-platform/runner/run_metal.py --phase confirmatory  Track A, Track C (defaults, tuned), sustained

Before any run it checks the conditions the plan requires and refuses to start otherwise:
- macOS;
- Low Power Mode off;
- no other metalpuffer process;
- no uncommitted change to tracked files (unless --allow-dirty);
- the binary and the evaluator built.

It keeps the machine awake with caffeinate for as long as it runs. Raw data goes to bench/cross-platform/runs/ (not
committed). Each run directory holds job.json (the job, its exact command and the outside measurements), the engine's
log and checkpoints. --resume skips runs that finished; in the tuning phase it evaluates any finished trial that was
not evaluated yet. A run that was interrupted is moved aside, rerun with the same seed, and both attempts are kept.
Each resume is recorded in session.json, with the code and binaries it ran.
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

RUNS = XP / "runs" / "metal"
BINARY = "./metalpuffer"  # relative to the repository root, the working directory of every run
GAP_S = 2.0  # pause between runs, except inside the sustained block
GIB = 1 << 30
MAX_SWAP_GROWTH = 2 * GIB
MIN_FREE_DISK = 2 * GIB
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
    session = {"phase": phase, "engine": "metalpuffer", "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "binary": {"file": BINARY, "sha256": envinfo.sha256_file(REPO / "metalpuffer")},
               "evaluator_sha256": envinfo.sha256_file(evaluate.EVALUATOR),
               "configs": {n: envinfo.sha256_file(p) for n, p in files.items() if p.exists()},
               "gap_s": GAP_S, "guard": {"max_swap_growth_bytes": MAX_SWAP_GROWTH, "min_free_disk_bytes": MIN_FREE_DISK},
               "order": [j.job_id for j in job_list], **pre}
    (session_dir / "session.json").write_text(json.dumps(session, indent=1))
    shutil.copy2(XP / "configs" / "tracks.json", session_dir / "tracks.json")


def record_resume(session_dir: Path, state: dict) -> None:
    path = session_dir / "session.json"
    session = json.loads(path.read_text())
    entry = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **state}
    path.write_text(json.dumps({**session, "resumes": [*session.get("resumes", []), entry]}, indent=1))


def needs_training(run_dir: Path) -> bool:
    """A run is trained unless it finished: job.json is written only after its process has exited."""
    return not (run_dir / "job.json").exists()


def finish_trial(run_dir: Path, tracks: dict, workers: int, evaluator: Path = evaluate.EVALUATOR) -> dict:
    """Track B: evaluates a finished trial, unless that was done, then prunes its checkpoints. Safe to repeat."""
    path = run_dir / "evals.json"
    evals = (json.loads(path.read_text()) if path.exists()
             else evaluate.evaluate_run(run_dir, tracks, until_crossing=True, workers=workers, evaluator=evaluator))
    evaluate.prune(run_dir, evals)
    return evals


def set_aside(run_dir: Path) -> None:
    attempt = 1
    while run_dir.with_name(f"{run_dir.name}.interrupted-{attempt}").exists():
        attempt += 1
    run_dir.rename(run_dir.with_name(f"{run_dir.name}.interrupted-{attempt}"))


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
    out = {"job": asdict(job), "command": cmd, "record": rec, "shaders": shader_source(run_dir / "stdout.log")}
    (run_dir / "job.json").write_text(json.dumps(out, indent=1))
    return out


def summarize(job: jobs.Job, out: dict) -> str:
    rec = out["record"]
    status = rec["killed_reason"] or (f"exit {rec['returncode']}" if rec["returncode"] else "ok")
    peak = rec["peak_footprint_bytes"]
    memory = f"footprint {peak / GIB:5.2f} GiB" if peak is not None else "footprint unknown"
    return f"{job.job_id:16s} {status:12s} {rec['wall_s']:8.1f}s  {memory}  rss {rec['max_rss_bytes'] / GIB:5.2f} GiB"


def write_sums(session_dir: Path) -> None:
    lines = [f"{envinfo.sha256_file(p)}  {p.relative_to(session_dir)}"
             for p in sorted(session_dir.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    (session_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=("tuning", "confirmatory"), required=True)
    parser.add_argument("--session", help="session name (default: phase and UTC time); reuse it with --resume")
    parser.add_argument("--resume", action="store_true", help="skip runs that already finished in this session")
    parser.add_argument("--dry-run", action="store_true", help="print the runs in order and stop")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="evaluation workers")
    args = parser.parse_args()

    tracks, space = jobs.load_tracks(), search.load_space()
    job_list = (jobs.tuning_jobs(tracks, space, "metalpuffer") if args.phase == "tuning"
                else jobs.confirmatory_jobs(tracks, "metalpuffer", load_tuned()))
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

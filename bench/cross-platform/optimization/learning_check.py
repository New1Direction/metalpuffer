"""Phase 9's learning-quality check (optimization/PLAN.md): the tuned arm's confirmatory runs again, with one engine
option on, launched and recorded exactly as run_metal.py launches and records them.

Run from the repository root, on an otherwise idle Mac, with the engine built at a clean commit:
    python3 bench/cross-platform/optimization/learning_check.py --option MP_MPS_GEMM=1 --seeds 101 130
Then evaluate the runs with the benchmark's evaluator:
    PYTHONPATH=bench/cross-platform python3 -m runner.evaluate bench/cross-platform/runs/metal/<session>/tuned-*/
A run that already finished (its job.json exists) is kept, so the same command resumes a stopped check.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from optimization.run_profile import TUNED_PATH, _extra_env  # noqa: E402
from runner import jobs, procs  # noqa: E402
from runner.run_metal import BINARY, REPO, RUNS, preflight, shader_source, write_session  # noqa: E402
from runner.session import GAP_S, MAX_SWAP_GROWTH, MIN_FREE_DISK, utc_now  # noqa: E402


def check_jobs(tracks: dict, tuned: dict, first: int, last: int) -> list[jobs.Job]:
    """The tuned arm's confirmatory jobs for seeds first..last, in seed order."""
    if first > last:
        raise ValueError("the first seed comes after the last")
    found = sorted((j for j in jobs.confirmatory_jobs(tracks, "metalpuffer", tuned)
                    if j.kind == "tuned" and first <= j.seed <= last), key=lambda j: j.seed)
    if len(found) != last - first + 1:
        raise ValueError(f"seeds {first}..{last} are not all confirmatory seeds")
    return found


def run_one(job: jobs.Job, tracks: dict, session_dir: Path, options: dict[str, str]) -> dict:
    run_dir = session_dir / job.job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = jobs.command(tracks, job, BINARY, run_dir.relative_to(REPO))
    guard = procs.memory_guard(MAX_SWAP_GROWTH, MIN_FREE_DISK, session_dir)
    record = procs.run(cmd, REPO, run_dir / "stdout.log", job.wall_limit_s, env={**os.environ, **options}, guard=guard)
    rec = asdict(record)
    rec["cwd"] = "."  # the repository root, as run_metal.py records it
    out = {"job": asdict(job), "command": cmd, "engine_options": options, "record": rec,
           "shaders": shader_source(run_dir / "stdout.log")}
    (run_dir / "job.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 9: the tuned arm's runs again, with one engine option on.")
    ap.add_argument("--option", action="append", required=True, help="the engine option, MP_NAME=VALUE")
    ap.add_argument("--seeds", nargs=2, type=int, required=True, metavar=("FIRST", "LAST"))
    ap.add_argument("--session", help="resume this session (a directory name under runs/metal)")
    args = ap.parse_args()
    options = _extra_env(args.option)
    tracks = jobs.load_tracks()
    job_list = check_jobs(tracks, json.loads(TUNED_PATH.read_text()), *args.seeds)
    pre = preflight(allow_dirty=False)
    session_dir = RUNS / (args.session or f"optcheck-{utc_now().replace(':', '').replace('-', '')}")
    if not (session_dir / "session.json").exists():
        session_dir.mkdir(parents=True, exist_ok=True)
        write_session(session_dir, "optcheck", job_list, pre)
        session = json.loads((session_dir / "session.json").read_text())
        (session_dir / "session.json").write_text(json.dumps({**session, "engine_options": options}, indent=1))
    for i, job in enumerate(job_list):
        if (session_dir / job.job_id / "job.json").exists():
            continue
        out = run_one(job, tracks, session_dir, options)
        print(f"{job.job_id}: exit {out['record']['returncode']}, {out['record']['wall_s']:.1f} s", flush=True)
        if i + 1 < len(job_list):
            time.sleep(GAP_S)
    print(f"session: {session_dir.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

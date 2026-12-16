"""What both platform runners share: session bookkeeping, resuming, Track B trials and checksums.

A session directory holds session.json (written when the session starts; each resume is appended to it), one
directory per run and, at the end, SHA256SUMS over every file in it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from runner import envinfo, evaluate, jobs

GAP_S = 2.0  # pause between runs, except inside the sustained block
GIB = 1 << 30
MAX_SWAP_GROWTH = 2 * GIB
MIN_FREE_DISK = 2 * GIB


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def record_resume(session_dir: Path, state: dict) -> None:
    path = session_dir / "session.json"
    session = json.loads(path.read_text())
    entry = {"utc": utc_now(), **state}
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
    """Moves an interrupted run's directory out of the way; the run is then repeated with the same seed."""
    attempt = 1
    while run_dir.with_name(f"{run_dir.name}.interrupted-{attempt}").exists():
        attempt += 1
    run_dir.rename(run_dir.with_name(f"{run_dir.name}.interrupted-{attempt}"))


def summarize(job: jobs.Job, out: dict) -> str:
    rec = out["record"]
    status = rec["killed_reason"] or (f"exit {rec['returncode']}" if rec["returncode"] else "ok")
    peak = rec.get("peak_footprint_bytes")
    memory = (f"footprint {peak / GIB:5.2f} GiB  " if peak is not None else "") + f"rss {rec['max_rss_bytes'] / GIB:5.2f} GiB"
    return f"{job.job_id:16s} {status:12s} {rec['wall_s']:8.1f}s  {memory}"


def write_sums(session_dir: Path) -> None:
    lines = [f"{envinfo.sha256_file(p)}  {p.relative_to(session_dir)}"
             for p in sorted(session_dir.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    (session_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n")

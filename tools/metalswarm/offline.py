"""CPU-only diagnostics. These tables can never be inserted into the final trial ledger."""

from __future__ import annotations

import time
from pathlib import Path
from statistics import fmean, median

from .bench import archive_replay
from .common import Blocked, atomic, read, require, seal, sha
from .monitor import problems, sample
from .workspace import verify_manifest


def replay_corpus(root, ref, scorer, source, *, max_wait=7200):
    root, scorer, source = map(lambda x: Path(x).resolve(), (root, scorer, source))
    root.mkdir(exist_ok=False, parents=True)
    verify_manifest(ref, full=True)
    rows = read(source / "historical.json")["rows"]
    require(len(rows) == 30 and len({r["seed"] for r in rows}) == 30, "archive coverage")
    seal(
        root / "plan.json",
        dict(
            seeds=[r["seed"] for r in rows],
            type="untimed CPU verification",
            reference=ref["digest"],
            scorer=sha(scorer / "release"),
            probe=sha(scorer / "check"),
        ),
    )
    completed, failed = [], []
    for row in rows:
        seed = row["seed"]
        until = time.monotonic() + max_wait
        while True:
            obs = sample(root, 0.5, pressure=False)
            # This is a correctness exercise, with no clocks eligible for a speed claim.
            # Use spare CPU even when the GPU is busy. Never override thermal or memory gates.
            if not problems(obs, timing=False) and obs["cpu"] is not None and obs["cpu"] < 30:
                break
            if time.monotonic() > until:
                raise Blocked("CPU unavailable for diagnostic")
            time.sleep(10)
        try:
            result = archive_replay(
                ref, scorer / "check", scorer / "release", source / str(seed), root / str(seed), seed
            )
            r = result["runs"]["packed"]
            require(
                r == result["runs"]["queue"]
                and r["games"] == row["games"]
                and r["score"] == row["score"]
                and r["decisions"] == row["decisions"],
                "archive mismatch",
            )
            completed.append(
                dict(
                    seed=seed,
                    score=r["score"],
                    decisions=r["decisions"],
                    games=r["games"],
                    policy=row["policy"],
                    audit_ms=result["audit"]["audit_ms"],
                    before=obs,
                    after=sample(root, 0.3, pressure=False),
                )
            )
        except Exception as e:
            failed.append(dict(seed=seed, error=str(e)))
        atomic(root / "progress.json", dict(completed=completed, failed=failed))
    verify_manifest(ref, full=True)
    report = dict(
        kind="archived export correctness checks, no fresh training",
        completed=len(completed),
        failures=failed,
        games=len(completed) * 1024,
        decisions=sum(r["decisions"] for r in completed),
        avg_points=fmean(r["score"] for r in completed) if completed else None,
        median_independent_audit_ms=median(r["audit_ms"] for r in completed) if completed else None,
    )
    seal(root / "conclusion.json", report)
    require(len(completed) == 30 and not failed, "incomplete archive crosscheck")
    return report

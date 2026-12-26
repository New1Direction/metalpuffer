"""CPU-only diagnostics. These tables can never be inserted into the final trial ledger."""

from __future__ import annotations

import time
from pathlib import Path
from statistics import fmean, median

from .bench import archive_replay
from .common import Blocked, atomic, read, require, seal, sha
from .diagnostic_pause import boundary, pause_aware_wait
from .monitor import problems, sample
from .workspace import verify_manifest


def replay_corpus(root, ref, scorer, source, *, max_wait=7200, resume=False):
    root, scorer, source = map(lambda x: Path(x).resolve(), (root, scorer, source))
    if not resume:
        root.mkdir(exist_ok=False, parents=True)
    verify_manifest(ref, full=True)
    rows = read(source / "historical.json")["rows"]
    require(len(rows) == 30 and len({r["seed"] for r in rows}) == 30, "archive coverage")
    plan = dict(
        seeds=[r["seed"] for r in rows],
        type="untimed CPU verification",
        reference=ref["digest"],
        scorer=sha(scorer / "release"),
        probe=sha(scorer / "check"),
    )
    completed, failed = [], []
    if not resume:
        seal(root / "plan.json", plan)
    else:
        require(
            read(root / "plan.json") == plan and not (root / "conclusion.json").exists(),
            "completed or changed corpus",
        )
        prior = (
            read(root / "progress.json")
            if (root / "progress.json").exists()
            else dict(completed=[], failed=[])
        )
        require(not prior["failed"], "previous failure retained")
        completed = prior["completed"]
        require(
            len(completed) < len(rows)
            and {x.name for x in root.iterdir() if x.is_dir()} == {str(x["seed"]) for x in completed},
            "incomplete launch or unexpected result",
        )
        for item, entry in zip(rows[: len(completed)], completed, strict=True):
            directory = root / str(item["seed"])
            receipt = read(directory / "verdict.json")
            require(
                all(item[k] == entry[k] for k in ("seed", "score", "policy", "games", "decisions"))
                and receipt["policy"] == entry["policy"]
                and receipt["seed"] == entry["seed"]
                and receipt["runs"]["queue"] == receipt["runs"]["packed"]
                and receipt["runs"]["queue"]["games"] == item["games"]
                and receipt["audit"]["audit_ms"] == entry["audit_ms"]
                and sha(directory / "verdict.json") == entry["receipt"],
                "earlier corpus result drift",
            )
    for row in rows[len(completed) :]:
        seed = row["seed"]
        until = time.monotonic() + max_wait
        while True:
            boundary(root.parent)
            obs = sample(root, 0.5, pressure=False)
            # This is a correctness exercise, with no clocks eligible for a speed claim.
            # Use spare CPU even when the GPU is busy. Never override thermal or memory gates.
            if not problems(obs, timing=False) and obs["cpu"] is not None and obs["cpu"] < 30:
                break
            if time.monotonic() > until:
                raise Blocked("CPU unavailable for diagnostic")
            pause_aware_wait(root.parent, 10)
        boundary(root.parent)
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
                    receipt=sha(root / str(seed) / "verdict.json"),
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

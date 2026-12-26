"""Durable pause receipts for the matched archival CPU timers.

Only an explicit pause or expiration before an arm may create a continuation.
Every measured output remains immutable, including the first arm of a partial
pair. A failure, missing receipt or unreported start is never retried.
"""

from __future__ import annotations

import time

from .common import read, require, seal, sha
from .diagnostic_pause import RESUMABLE


def sequence(plan):
    return [
        (item["seed"], arm)
        for item in plan["order"]
        for arm in (item["first"], "queue" if item["first"] == "packed" else "packed")
    ]


def captured(out, count, plan, *, strict):
    files = {}
    for index, (seed, arm) in enumerate(sequence(plan)):
        base = out / str(seed)
        outputs = [base / (arm + suffix) for suffix in (".json", "-result.json", ".csv.gz")]
        if index < count:
            for f in outputs:
                require(f.resolve() == f and f.is_file(), "a completed arm vanished")
                files[str(f.relative_to(out))] = sha(f)
        elif strict:
            require(not any(f.exists() for f in outputs), "unacknowledged CPU launch")
        if index % 2:
            audit = base / "audit"
            if index < count:
                require((audit / "audit.json").is_file(), "incomplete independent audit")
                for f in sorted(audit.rglob("*")):
                    if f.is_file():
                        require(f.resolve() == f, "untrusted audit path")
                        files[str(f.relative_to(out))] = sha(f)
            elif strict:
                require(not audit.exists(), "unexpected early audit")
    return files


def validate(out, plan, record, *, strict):
    require(
        not plan["profile"]
        and not plan["eligible"]
        and plan == read(out / "plan.json")
        and record["reason"] in RESUMABLE
        and record["plan"] == sha(out / "plan.json"),
        "unrecognized pause",
    )
    rows, partial, sensors = record["rows"], record["partial"], record["resources"]
    count = len(rows) * 2 + len(partial)
    items = sequence(plan)
    require(
        0 <= count < len(items)
        and len(partial) <= 1
        and [r["seed"] for r in rows] == [item["seed"] for item in plan["order"][: len(rows)]]
        and record["files"] == captured(out, count, plan, strict=strict),
        "changed CPU comparison",
    )
    if partial:
        seed, arm = items[count - 1]
        result = read(out / str(seed) / (arm + "-result.json"))
        require(
            partial[0]["arm"] == arm
            and partial[0]["ms"] == result["archive_eval_ns"] / 1e6
            and partial[0]["games"] == plan["order"][len(rows)]["games"],
            "partial clock drift",
        )
    if count:
        from .score_audit import resource_check

        resource_check(sensors, [], expected=items[:count])
    else:
        require(not any("step" in r for r in sensors), "unreported measurement")


def previous(out, plan, *, complete=None):
    files = sorted((out / "handoffs").glob("*.json"))
    tail = None
    last = None
    for i, file in enumerate(files):
        require(file.name == f"{i:04d}.json" and not file.stat().st_mode & 0o222, "noncontiguous handoffs")
        rec = read(file)
        require(rec["parent"] == last, "altered handoff chain")
        validate(out, plan, rec, strict=complete is None and i == len(files) - 1)
        if tail:
            require(
                rec["resources"][: len(tail["resources"])] == tail["resources"]
                and rec["rows"][: len(tail["rows"])] == tail["rows"],
                "continuation removed earlier samples",
            )
        tail = rec
        last = sha(file)
    if complete is not None:
        if tail:
            require(
                read(out / "resources.json")[: len(tail["resources"])] == tail["resources"]
                and complete["rows"][: len(tail["rows"])] == tail["rows"],
                "final data lost pre-pause evidence",
            )
        require(complete.get("handoff") == last, "checkpoint chain differs from final record")
    return tail, last


def interrupt(out, plan, rows, partial, sensors, reason):
    prior = sorted((out / "handoffs").glob("*.json"))
    count = len(rows) * 2 + len(partial)
    rec = dict(
        at=time.time_ns(),
        reason=reason,
        plan=sha(out / "plan.json"),
        rows=rows,
        partial=partial,
        resources=sensors,
        files=captured(out, count, plan, strict=True),
        parent=sha(prior[-1]) if prior else None,
    )
    validate(out, plan, rec, strict=True)
    seal(out / "handoffs" / f"{len(prior):04d}.json", rec)


def load(out, plan):
    require(
        not (out / "result.json").exists() and not (out / "resources.json").exists(),
        "terminal attempt retained",
    )
    record, last = previous(out, plan)
    require(record is not None, "no pausable preflight found")
    return record["rows"], record["partial"], record["resources"], last

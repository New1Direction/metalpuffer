"""Readiness, phase boundaries, elapsed wall time and durable coverage."""

from __future__ import annotations

import time
from statistics import median

from .activity import verify_roles
from .capacity import forecast, service
from .common import DAY, require, strict_loads
from .roles import PILOT, PROTECTED, ROLES


def readiness(j, pilot):
    required = set(PILOT if pilot else ROLES)
    ids = {
        r["id"]
        for r in j.rows("""SELECT a.id FROM agents a WHERE decisions>0 AND contributions>0
              AND EXISTS(SELECT 1 FROM inference i WHERE i.agent=a.id AND i.state='used'
                        AND i.elapsed>0 AND LENGTH(i.response)>0)""")
    }
    return dict(required=len(required), credited=len(ids & required), missing=sorted(required - ids))


def campaign_participation(j):
    """A readiness interview alone cannot demonstrate a day of active research."""
    start = j.get("start")
    if not start:
        return dict(total=0, missing=sorted(ROLES), contributions={})
    rows = j.rows(
        """SELECT agent,COUNT(*) n FROM inference WHERE state='used' AND at>=?
                   AND at<? AND elapsed>0 AND LENGTH(response)>0 GROUP BY agent""",
        start,
        j.get("freeze_by", j.get("deadline")),
    )
    counts = {r["agent"]: r["n"] for r in rows if r["agent"] in ROLES}
    return dict(total=len(counts), missing=sorted(set(ROLES) - set(counts)), contributions=counts)


def pass_pilot(j, eid, drill):
    from .faults import verify_pilot_drill

    e = j.one("SELECT * FROM experiments WHERE id=?", eid)
    require(not readiness(j, True)["missing"], "not all pilot roles acted")
    verify_roles(j, pilot=True)
    require(
        e
        and e["kind"] == "pilot"
        and e["state"] in ("accepted", "rejected", "inconclusive")
        and e["review"]
        and e["owner"] != e["reviewer"],
        "pilot needs independent review",
    )
    info = strict_loads(e["outcome"])
    require(info["audit"] and info["reproduced"] and info["crossed"], "pilot lacks replay or parity")
    baseline = j.get("initial_baseline")
    require(
        baseline and baseline["complete"] and baseline["count"] == 30 and j.get("profile_summary"),
        "incomplete baseline",
    )
    require(
        j.get("release_proof") and j.get("reference_digest") and j.get("model_hash"),
        "unattested pilot dependencies",
    )
    require(j.get("model_probe", {}).get("passed"), "no local inference evidence")
    verify_pilot_drill(j)
    require(
        drill["passed"]
        and drill["crash"]["deadline_unchanged"]
        and drill["monitor"]["deadline_unchanged"]
        and j.get("pilot_watchdog_recovered", {}).get("exit") == 76
        and len(drill["invalid"]) == 5,
        "invalid result or crash drill missing",
    )
    res = [
        strict_loads(r["detail"]) for r in j.rows("SELECT detail FROM resources ORDER BY id DESC LIMIT 20")
    ]
    require(
        len(res) >= 2
        and all(r["thermal"] and r.get("available_mb") and r.get("swapouts") is not None for r in res),
        "missing resource evidence",
    )
    cross = j.results(f"x{eid}-cross")
    repeat = j.results(f"x{eid}-repeat")
    pairs = j.results(f"x{eid}-pairs")
    require(
        len(cross) == 16
        and len(repeat) == 4
        and len(pairs) == 20
        and len(set(r["seed"] for r in pairs)) == 10
        and len(set(r["seed"] for r in cross)) == 4,
        "incomplete pilot trial counts",
    )
    require(not {r["seed"] for r in pairs} & {r["seed"] for r in cross}, "pilot seed reuse")
    rows = cross + repeat + pairs
    require(
        rows and all(r["state"] == "verified" and r["probe"] and r["audit"] for r in rows),
        "incomplete pilot",
    )
    costs = [(r["wall_ms"] + r["audit_ms"]) / 1000 for r in rows]
    # Budget 1.75 times the slowest pilot launch plus idle gates, independent
    # rebuilds, shared-trainer regression, replication and the final report.
    reserve = max(4 * 3600, 220 * (1.75 * max(costs) + 3) + 3600)
    require(reserve < 20 * 3600, "measured audit leaves too little research time")
    slots = service(j, groups=(f"x{eid}-cross", f"x{eid}-pairs", f"x{eid}-repeat"))
    require(len(slots) == len(costs), "pilot service observations missing")
    capacity = forecast(slots, reserve)
    result = dict(
        experiment=eid,
        revision=e["revision"],
        verdict=e["state"],
        observations=len(costs),
        median_cost_s=median(costs),
        max_cost_s=max(costs),
        reserve_s=capacity["reserve_s"],
        validation_capacity=capacity,
        at=time.time(),
    )
    with j.tx():
        j.set("pilot_passed", result)
        j.set("phase", "arming")
        j.event("supervisor", "pilot_passed", result)
    return result


def start_clock(j):
    """Only reachable from the real worker after its complete readiness check."""
    if j.get("start") is not None:
        require(j.get("deadline") == j.get("start") + DAY, "deadline drift")
        return
    pilot = j.get("pilot_passed")
    require(
        pilot and j.get("model_probe", {}).get("passed") and j.get("initial_baseline"), "incomplete pilot"
    )
    roster = readiness(j, False)
    require(not roster["missing"] and len(ROLES) == 32 and len(PROTECTED) >= 4, "fleet not operational")
    require(j.one("SELECT COUNT(*) n FROM agents WHERE protected=1")["n"] >= 4, "protected capacity")
    require(
        j.one("SELECT id FROM experiments WHERE kind='pilot' AND review IS NOT NULL"),
        "no completed experimental lifecycle",
    )
    require(j.one("SELECT id FROM launches WHERE state='verified'"), "no real launches")
    require(j.get("requested") == "run" and j.get("dashboard_ready"), "not ready to launch")
    verify_roles(j)
    j.seal_schedule()
    with j.tx():
        now = time.time()
        j.set("start", now)
        j.set("deadline", now + DAY)
        j.set("freeze_by", now + DAY - pilot["reserve_s"])
        j.set("capacity", pilot["validation_capacity"] | dict(at=now, freeze_by=j.get("freeze_by")))
        j.set("phase", "controls")
        j.set("heartbeat", now)
        j.set("last_rank", now - 3600)
        j.event(
            "supervisor",
            "fleet_live",
            dict(
                count=32,
                start=now,
                deadline=now + DAY,
                freeze_by=j.get("freeze_by"),
                commitment=j.get("commitment"),
            ),
        )


def phase(j, now=None):
    now = time.time() if now is None else now
    if j.get("finished"):
        return "finished"
    if j.get("requested") == "stop":
        return "stopping"
    if not j.get("start"):
        return j.get("phase", "setup")
    if now >= j.get("deadline"):
        return "deadline"
    if j.get("requested") == "pause":
        return "paused"
    if j.get("freeze"):
        return "replication" if j.get("final_complete") else "holdout"
    if now >= j.get("freeze_by"):
        return "freeze"
    if now >= min(j.get("start") + 16 * 3600, j.get("freeze_by") - 4 * 3600):
        return "integration"
    if now >= j.get("start") + 2 * 3600:
        return "search"
    return "controls"


def coverage(j, now=None):
    now = time.time() if now is None else now
    start, deadline = j.get("start"), j.get("deadline")
    if start is None:
        return dict(
            start=None,
            deadline=None,
            elapsed=0,
            remaining=None,
            observed=0,
            downtime=0,
            fraction=0,
            full=False,
            wall_complete=False,
        )
    end = min(deadline, now, j.get("finished", {}).get("at", now))
    elapsed = max(0, end - start)
    intervals = [(r["start"], r["stop"]) for r in j.rows("SELECT * FROM clocks")]
    if j.get("inactive"):
        intervals.append((j.get("inactive")["at"], end))
    last = j.get("heartbeat")
    if last and end - last > 90:
        intervals.append((last, end))
    stop = start
    down = 0
    for a, b in sorted(intervals):
        right = min(b, end)
        down += max(0, right - max(a, stop, start))
        stop = max(stop, right)
    observed = max(0, elapsed - down)
    complete = elapsed >= DAY
    return dict(
        start=start,
        deadline=deadline,
        elapsed=elapsed,
        remaining=max(0, deadline - now),
        downtime=down,
        observed=observed,
        fraction=observed / DAY,
        wall_complete=complete,
        full=bool(
            complete
            and not down
            and readiness(j, False)["credited"] == 32
            and campaign_participation(j)["total"] == 32
        ),
    )


def inactive(j, reason):
    with j.tx():
        if not j.get("inactive"):
            j.set("inactive", dict(at=time.time(), reason=reason))
            j.event("supervisor", "waiting", dict(reason=reason))
        j.set("blocker", reason)
        j.beat()


def active(j):
    if j.get("inactive"):
        with j.tx():
            gap = j.get("inactive")
            j.gap(gap["at"], time.time(), gap["reason"])
            j.set("inactive", None)
            j.set("blocker", None)
            j.event("supervisor", "work_resumed", dict(previous=gap["reason"]))
    j.beat()

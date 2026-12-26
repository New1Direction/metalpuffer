"""Reserve final validation time from real launch costs. Scheduling only, never trial latency."""

from __future__ import annotations

import time
from statistics import fmean

from .common import SCHEDULE, finite, require

SLOTS = 2 * (SCHEDULE["pairs"] + SCHEDULE["first_second_rebuilds"])
# A pressured machine may require a much earlier freeze. Preserve a minimum
# four-hour research window and flag when validation may not fit.
MAX_RESERVE = 20 * 3600


def arrive(j, number):
    """Record the first attempt before waiting for any idle gate or machine lock."""
    key = f"arrival:{number}"
    if j.get(key) is None:
        with j.tx():
            if j.get(key) is None:
                j.set(key, time.time())


def service(j, *, groups=(), since=None):
    """Durations of completed slots including idle waits and independent audit.

    Waiting across interruptions is retained. A queue entry that never ran is
    never counted as a completed observation. No policy or score is queried.
    """
    require(bool(groups) != (since is not None), "select one observation window")
    clause = "group_name IN (" + ",".join("?" for _ in groups) + ")" if groups else "started>=?"
    rows = j.rows(
        """SELECT id,started,finished FROM launches WHERE state='verified' AND """
        + clause
        + " ORDER BY id DESC LIMIT 40",
        *(groups or (since,)),
    )
    points = []
    for row in rows:
        arrival = finite(j.get(f"arrival:{row['id']}"), "queue arrival")
        first = finite(row["started"], "reservation")
        end = finite(row["finished"], "slot completion")
        require(arrival <= first < end, "nonmonotone launch service time")
        points.append((row["id"], first - arrival, end - first))
    return points


def forecast(points, floor_s):
    """Use a 20% cushion on observed total slot cost, plus an hour for builds."""
    require(points and 0 < floor_s <= MAX_RESERVE, "invalid reserve inputs")
    wait = fmean(p[1] for p in points)
    run = fmean(p[2] for p in points)
    projected = SLOTS * 1.2 * (wait + run) + 3600
    required = max(floor_s, projected)
    return dict(
        observations=len(points),
        last_launch=points[0][0],
        mean_wait_s=wait,
        mean_occupied_s=run,
        validation_slots=SLOTS,
        pilot_floor_s=floor_s,
        projected_s=projected,
        reserve_s=min(required, MAX_RESERVE),
        at_risk=required > MAX_RESERVE,
    )


def reassess(j):
    """Only development observations may advance the freeze. The deadline is immutable."""
    start = j.get("start")
    if not start or j.get("freeze") or j.get("chosen") or time.time() >= j.get("freeze_by"):
        return
    data = service(j, since=start)
    if len(data) < 10 or data[0][0] == j.get("capacity", {}).get("last_launch"):
        return
    window = forecast(data, j.get("pilot_passed")["reserve_s"])
    with j.tx():
        now = time.time()
        old = j.get("freeze_by")
        proposed = j.get("deadline") - window["reserve_s"]
        new = min(old, max(now, proposed))
        window.update(at=now, freeze_by=new, at_risk=window["at_risk"] or proposed < now)
        if new < old:
            j.set("freeze_by", new)
        j.set("capacity", window)
        j.event("supervisor", "freeze_advanced" if new < old else "validation_capacity", window)

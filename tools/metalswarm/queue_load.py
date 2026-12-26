"""Recover the original four-lane queue's active widths from archived, audited games.

Every group issues a batched reference forward until its last game ends.
The ordered lengths fully determine the counts below. They don't measure
wall time and don't make assumptions about core speeds or scheduling.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from statistics import fmean, median

from .common import digest, require
from .legacy_replay import WEAK, verify_cohort
from .statistics import percentile
from .validate import episode_bytes


def occupancy(lengths):
    require(
        len(lengths) > 0
        and len(lengths) % 4 == 0
        and all(type(v) is int and 1 <= v <= 36000 for v in lengths),
        "invalid lane lengths",
    )
    single = double = triple = full = 0
    for i in range(0, len(lengths), 4):
        a, b, c, d = sorted(lengths[i : i + 4])
        full += a
        triple += b - a
        double += c - b
        single += d - c
    total = single + double + triple + full
    active = single + 2 * double + 3 * triple + 4 * full
    require(
        sum(lengths) == active and total == sum(max(lengths[i : i + 4]) for i in range(0, len(lengths), 4)),
        "group occupancy accounting differs",
    )
    return dict(
        one_live=single,
        two_live=double,
        three_live=triple,
        four_live=full,
        batch_calls=total,
        decisions=active,
        unused_slots=4 * total - active,
    )


def measure(root, item):
    raw = episode_bytes(Path(root) / "inputs" / f"{item['position']:03d}" / "episodes.csv.gz")
    require(item["games"] == digest(raw) and item["identical"] is True, "queue input not a verified policy")
    rows = [list(map(int, line.split(b","))) for line in raw.splitlines()[1:]]
    require(
        [r[0] for r in rows] == list(range(1024)) and sum(r[2] for r in rows) == item["score"] * 1024,
        "queue input order or score",
    )
    length = [row[4] for row in rows]
    profile = occupancy(length)
    require(profile["decisions"] == item["decisions"], "live workload mismatch")
    return (
        {k: item[k] for k in ("seed", "phase", "rollouts", "score", "games", "policy", "truncated")}
        | profile
        | dict(
            training_steps=item["rollouts"] * 16384,
            perfect_games=sum(row[2] == 864 for row in rows),
            p95_steps=percentile(length, 0.95),
            max_steps=max(length),
            decisions_after_half_cap=sum(max(0, t - 18000) for t in length),
            cpu_budget_ns_per_decision=230000000 / profile["decisions"],
        )
    )


def describe(policies):
    require(policies, "no policies")
    points = [r["score"] for r in policies]
    widths = [sum(r[name + "_live"] for r in policies) for name in ("one", "two", "three", "four")]
    decisions = sum(r["decisions"] for r in policies)
    batch_calls = sum(widths)
    require(
        decisions == sum(i * v for i, v in enumerate(widths, 1))
        and sum(r["unused_slots"] for r in policies) == 4 * batch_calls - decisions,
        "workload total",
    )
    return dict(
        policies=len(policies),
        games=len(policies) * 1024,
        successes=sum(p >= 700 for p in points),
        mean_score=fmean(points),
        p10_score=percentile(points, 0.1),
        minimum_score=min(points),
        median_live_decisions=median(r["decisions"] for r in policies),
        live_decisions=decisions,
        games_at_864=sum(r["perfect_games"] for r in policies),
        truncated=sum(r["truncated"] for r in policies),
        batch_calls=batch_calls,
        calls_by_active_width=widths,
        mean_active_lanes=decisions / batch_calls,
        percent_calls_one_live=100 * widths[0] / batch_calls,
        percent_calls_half_or_less=100 * sum(widths[:2]) / batch_calls,
        percent_unused_slots=100 * (1 - decisions / (4 * batch_calls)),
        percent_live_after_half_cap=100 * sum(r["decisions_after_half_cap"] for r in policies) / decisions,
        median_cpu_budget_ns_per_decision=median(r["cpu_budget_ns_per_decision"] for r in policies),
    )


def characterize(root, verified):
    groups = verify_cohort(verified)
    require(all(x.get("identical") is True for x in verified), "incomplete prior replay")
    rows = [measure(root, g[0]) for g in groups.values()]
    require(
        Counter(r["rollouts"] for r in rows) == {172: 170, **{k: 6 for k in WEAK}},
        "unexpected schedule counts",
    )
    by_budget = [
        dict(rollouts=k, training_steps=k * 16384) | describe([x for x in rows if x["rollouts"] == k])
        for k in WEAK + [172]
    ]
    misses = [r for r in rows if r["rollouts"] == 172 and r["score"] < 700]
    analysis = dict(
        kind="Historical lane occupancy, 200 distinct policies",
        eligible=False,
        training_launches=0,
        interpretation="Observed decision counts only. The budget groups use different seeds. Slot counts do not predict wall time.",
        fixed_scorer_budget_ms=230,
        live_lanes_per_batch=[1, 2, 3, 4],
        by_budget=by_budget,
        full_budget_misses=[{k: r[k] for k in ("phase", "seed", "score", "decisions")} for r in misses],
        full_budget_passes=describe([r for r in rows if r["rollouts"] == 172 and r["score"] >= 700]),
        all_policies=describe(rows),
    )
    return analysis, rows

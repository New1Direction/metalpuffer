"""Preregistered inference at the training-seed level, never at game level."""

from __future__ import annotations

import math
from random import Random
from statistics import fmean, median

from .common import CONTRACT, SCHEDULE, finite, require

DRAWS = CONTRACT["statistics"]["bootstrap_draws"]


def percentile(seq, p):
    values = sorted(seq)
    require(len(values) and 0 <= p <= 1, "invalid quantile")
    i = (len(values) - 1) * p
    lo = math.floor(i)
    return values[lo] + (values[math.ceil(i)] - values[lo]) * (i - lo)


def summary(values):
    return dict(
        n=len(values),
        mean=fmean(values),
        p10=percentile(values, 0.10),
        median=median(values),
        p90=percentile(values, 0.90),
        p95=percentile(values, 0.95),
        worst=max(values),
        minimum=min(values),
    )


def paired_bootstrap(controls, candidates, draws=DRAWS):
    require(len(controls) == len(candidates) > 0, "unpaired bootstrap")
    n = len(candidates)
    diff = [b["score"] - a["score"] for a, b in zip(controls, candidates)]
    latency = [b["wall_ms"] for b in candidates]
    savings = [a["wall_ms"] - b["wall_ms"] for a, b in zip(controls, candidates)]
    r = Random(7274609)
    speeds, qualities, saved = [], [], []
    for _ in range(draws):
        ix = [r.randrange(n) for _ in range(n)]
        speeds.append(median(latency[i] for i in ix))
        qualities.append(fmean(diff[i] for i in ix))
        saved.append(median(savings[i] for i in ix))
    return dict(
        unit="paired training seed",
        draws=draws,
        upper95_ms=percentile(speeds, 0.95),
        lower95_delta_points=percentile(qualities, 0.05),
        median_saving_ms=median(savings),
        lower95_saving_ms=percentile(saved, 0.05),
        mean_delta_points=fmean(diff),
    )


def paired(rows, order, *, final=False):
    """Validate exact order before summarizing. A bad trial cannot silently disappear."""
    require(len({p["seed"] for p in order}) == len(order) > 0, "duplicate or missing seed")
    if final:
        require(len(order) == SCHEDULE["pairs"], "final requires exactly 100 pairs")
        for pos in range(0, len(order), 10):
            require(sum(p["first"] == "baseline" for p in order[pos : pos + 10]) == 5, "imbalanced block")
        lo, hi = SCHEDULE["final_seed_range"]
        require(all(type(p["seed"]) is int and lo <= p["seed"] <= hi for p in order), "seed range")
    expected = []
    for pair in order:
        arms = ["baseline", "candidate"]
        require(pair["first"] in arms, "bad order")
        if pair["first"] == "candidate":
            arms.reverse()
        expected.extend((pair["seed"], arm) for arm in arms)
    failures = []
    if len(rows) != len(expected):
        failures.append(f"expected {len(expected)} launches, found {len(rows)}")
    for i, ((seed, arm), row) in enumerate(zip(expected, rows)):
        if (row.get("seed"), row.get("arm")) != (seed, arm):
            failures.append(f"launch {i + 1} violates preregistered order")
        elif row.get("state") != "verified" or row.get("audit") is not True or row.get("probe") is not True:
            failures.append(f"launch {i + 1} unverified")
        else:
            try:
                require(0 <= finite(row["score"], "score") <= 864, "score outside range")
                require(finite(row["wall_ms"], "wall") > 0, "wall clock")
                for key in ("policy", "games"):
                    require(len(row[key]) == 64 and int(row[key], 16) >= 0, f"bad {key} digest")
            except (KeyError, ValueError, TypeError, OverflowError) as exc:
                failures.append(f"launch {i + 1} {exc}")
    base = dict(
        final=final,
        pairs=len(order),
        complete=not failures,
        failures=failures,
        passed=False,
        quality=False,
        speed=False,
        severity="inconclusive",
    )
    if failures:
        return base
    arms = {arm: [row for row in rows if row["arm"] == arm] for arm in ("baseline", "candidate")}
    x, y = arms.values()
    exact = all(all(a[k] == b[k] for k in ("policy", "games", "score")) for a, b in zip(x, y))
    b = paired_bootstrap(x, y, DRAWS if final else 2000)
    for arm, data in arms.items():
        points = [r["score"] for r in data]
        base[arm] = dict(
            latency_ms=summary([r["wall_ms"] for r in data]),
            points=summary(points),
            successes=sum(p >= 700 for p in points),
        )
    ref, alt = base["baseline"], base["candidate"]
    perfect = alt["successes"] == len(y)
    quality = perfect and (
        exact
        or (
            b["lower95_delta_points"] >= 0
            and alt["points"]["p10"] >= ref["points"]["p10"]
            and alt["successes"] >= ref["successes"]
        )
    )
    targets = {}
    for ms in CONTRACT["statistics"]["targets_ms"]:
        mid = alt["latency_ms"]["median"] < ms
        strict = mid and b["upper95_ms"] < ms
        targets[str(ms)] = dict(
            median=mid,
            median_only=mid and not strict,
            speed=strict,
            joint=sum(r["score"] >= 700 and r["wall_ms"] < ms for r in y) / len(y),
            eligible=bool(final and strict and quality),
        )
    speed = targets["500"]["speed"]
    base.update(
        bootstrap=b,
        exact=exact,
        quality=quality,
        speed=speed,
        targets=targets,
        passed=bool(final and speed and quality),
        severity="complete",
        quality_label="below 700"
        if not perfect
        else "identical"
        if exact
        else "zero-loss supported"
        if quality
        else "quality unproven",
    )
    return base


def stage_budgets(rows):
    """Median with bootstrap uncertainty for each measured stage, with no imputation."""
    fields = (
        "engine_ms",
        "exit_ms",
        "overhead_ms",
        "eval_ms",
        "wall_ms",
        "audit_ms",
        "startup_ms",
        "checkpoint_ms",
        "export_ms",
        "rollout_ms",
        "train_ms",
        "sync_ms",
        "sps",
        "steps",
        "score",
        "decisions",
        "score_per_million_steps",
        "peak_child_mib",
        "reference_ms",
    )
    out = {}
    for field in fields:
        values = [r[field] for r in rows if r.get(field) is not None]
        if not values:
            continue
        rnd = Random(7274609)
        samples = [median(rnd.choices(values, k=len(values))) for _ in range(1000)]
        out[field] = {
            **summary(values),
            "lower": percentile(samples, 0.025),
            "upper": percentile(samples, 0.975),
        }
    return out

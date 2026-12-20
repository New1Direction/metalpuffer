"""Seed, not evaluation episode, is the experimental unit."""

from __future__ import annotations

import functools
import math
import random
from statistics import mean, median, stdev

from common import require
from design import P
from session import stats, crossing


@functools.lru_cache(maxsize=8)
def resamples(n):
    # Fixed indices across all columns with the same n and sorted paired seeds.
    rng = random.Random(P["bootstrap_seed"])
    return [
        tuple(rng.randrange(n) for _ in range(n)) for _ in range(P["bootstrap_count"])
    ]


def pct(ordered, q):
    index = q * (len(ordered) - 1)
    i = int(index)
    if index == i:
        return ordered[i]
    return ordered[i] + (index - i) * (ordered[i + 1] - ordered[i])


def interval(x):
    x.sort()
    return [pct(x, 0.025), pct(x, 0.975)]


def describe(values, ci=True):
    clean = list(values)
    if not clean:
        return {"n": 0}
    require(all(math.isfinite(x) for x in clean), "nonfinite summary input")
    n = len(clean)
    a = sorted(clean)
    result = dict(
        n=n,
        mean=mean(a),
        median=median(a),
        sd=stdev(a) if n > 1 else None,
        p90=pct(a, 0.90),
        p95=pct(a, 0.95),
        minimum=a[0],
        maximum=a[-1],
    )
    if ci:
        means = []
        medians = []
        for indices in resamples(n):
            v = [clean[i] for i in indices]
            means.append(sum(v) / n)
            medians.append(median(v))
        result.update(mean_ci=interval(means), median_ci=interval(medians))
    return result


def rate(k, n):
    return dict(k=k, n=n, rate=k / n, ci=list(stats.wilson_ci(k, n)))


def survival(observations):
    times, events = zip(*observations)
    require(min(times) >= 0, "negative crossing")
    rows = stats.kaplan_meier(times, events)
    return dict(
        success=rate(sum(events), len(events)),
        km=stats.km_median(times, events),
        survival=rows,
        observed_or_censor=describe(times, ci=False),
        event_only_secondary=describe([t for t, e in observations if e]),
    )


def log_crossing(record, threshold):
    x = record.get("log_crossings", {}).get(str(threshold))
    if x is not None:
        return x["active_s"], 1
    return record.get("active_s", 0), 0


def threshold_table(runs):
    return {
        str(k): {
            clock: survival([crossing(r, k, clock) for r in runs])
            for clock in ("train_s", "verified_s", "steps")
        }
        for k in P["thresholds"]
    }


def quick_km(pairs):
    # Event before censor when tied. stats.km_median supplies reported CIs.
    # This version avoids calculating a CI inside each resample.
    risk = len(pairs)
    s = 1.0
    for t, minus_event in sorted((round(x, stats.TIE_DECIMALS), -e) for x, e in pairs):
        if minus_event:
            s *= (risk - 1) / risk
            if s <= 0.5 + 1e-12:
                return t
        risk -= 1
    return None


def km_ratio(metal, cuda):
    require(len(metal) == len(cuda) > 0, "unpaired")
    n = len(metal)
    med1 = quick_km(metal)
    med2 = quick_km(cuda)
    if not med1 or not med2:
        return {"n": n, "ratio": None, "reason": "KM median unreached or zero"}
    draws = []
    for sample in resamples(n):
        a = quick_km([metal[i] for i in sample])
        b = quick_km([cuda[i] for i in sample])
        if a and b:
            draws.append(b / a)
    # Do not discard bootstraps with unreached medians. Conservatively bound
    # either tail by assigning unresolved ratios to that tail.
    missing = P["bootstrap_count"] - len(draws)
    draws.sort()
    lo = (P["bootstrap_count"] - 1) * 0.025
    hi = (P["bootstrap_count"] - 1) * 0.975
    lower = (
        None
        if math.floor(lo) < missing
        else pct(draws, (lo - missing) / (len(draws) - 1))
    )
    upper = None if math.ceil(hi) >= len(draws) else pct(draws, hi / (len(draws) - 1))
    return dict(n=n, ratio=med2 / med1, ci=[lower, upper], unresolved_draws=missing)


def rate_ratio(metal, cuda):
    require(
        len(metal) == len(cuda) > 0 and min(metal) > 0 and min(cuda) > 0,
        "invalid paired rates",
    )
    samples = [
        median(metal[i] for i in idx) / median(cuda[i] for i in idx)
        for idx in resamples(len(metal))
    ]
    return dict(n=len(metal), ratio=median(metal) / median(cuda), ci=interval(samples))


def noninferiority(metal, cuda):
    n = len(metal)
    require(n == len(cuda) and n > 0, "unpaired scores")

    def test(x, y):
        d = [
            a - (1 - P["noninferiority_margin"]) * b for a, b in zip(x, y, strict=True)
        ]
        samples = sorted(sum(d[i] for i in ids) / n for ids in resamples(n))
        lower = pct(samples, 0.05)
        return dict(mean_margin=mean(d), lower95=lower, passes=lower > 0)

    left = test(metal, cuda)
    right = test(cuda, metal)
    return dict(
        n=n,
        relative_margin=P["noninferiority_margin"],
        metal=left,
        cuda=right,
        mutual=left["passes"] and right["passes"],
    )


def paired(metal, cuda):
    require(
        [r["job"]["seed"] for r in metal] == [r["job"]["seed"] for r in cuda],
        "seed pairing",
    )
    result = {
        "thresholds": {
            str(k): km_ratio(
                [crossing(r, k) for r in metal], [crossing(r, k) for r in cuda]
            )
            for k in P["thresholds"]
        }
    }
    if not all(r["complete"] for r in metal + cuda):
        result["reason"] = "Incomplete pairs. Withhold quality and throughput."
        return result
    result.update(
        quality=noninferiority(
            *[[r["checkpoints"][-1]["score"] for r in side] for side in (metal, cuda)]
        ),
        steady_sps=rate_ratio(
            *[[r["steady_sps"] for r in side] for side in (metal, cuda)]
        ),
    )
    return result

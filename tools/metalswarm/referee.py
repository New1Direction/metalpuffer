"""Second arithmetic path for the sealed 100 pairs.

Read each launch from disk. Preserve integer nanoseconds and raw point sums
through resampling. Only the preregistered PRNG and its draw order are shared
with the primary estimate. This is an audit, never a fallback estimator.
"""

from __future__ import annotations

import gzip
import math
import random
import zlib
from pathlib import Path

from .common import digest, read, require, sha


def raw_record(row, seed, arm):
    folder = Path(row["folder"])
    trial = folder / "trial"
    result = read(trial / "result.json")
    require(
        row["state"] == "verified"
        and row["audit"] is True
        and row["probe"] is True
        and row["arm"] == arm
        and row["seed"] == result["training_seed"] == seed
        and type(result["seed"]) is int
        and result["seed"] == row["eval_seed"] == seed + 7000000,
        "raw trial order, seed or parity differs",
    )
    start, exit_at, end = result["ticks"]
    require(
        all(type(v) is int for v in (start, exit_at, end))
        and 0 < start < exit_at < end
        and row["wall_ms"] == (end - start) / 1_000_000
        and result["launch_to_score_s"] == (end - start) / 1_000_000_000,
        "raw trial clock drift",
    )
    export = sha(trial / "net.mpw")
    stream = trial / "episodes.csv.gz"
    with gzip.open(stream, "rb") as game, gzip.open(folder / "audit" / "reference.csv.gz", "rb") as ref:
        raw = game.read(1 << 20)
        require(len(raw) < 1 << 20 and raw == ref.read(1 << 20), "raw CSV differs from independent replay")
    games = digest(raw)
    require(
        export == row["policy"] == result["mpw_sha256"]
        and games == row["games"]
        and sha(stream) == result["episode_sha256"],
        "raw trial digest drift",
    )
    header, *lines = raw.splitlines()
    require(header == b"env,episode,score,frames,steps,truncated" and len(lines) == 1024, "raw lane count")
    total = decisions = truncated = 0
    for lane, line in enumerate(lines):
        fields = line.split(b",")
        require(len(fields) == 6 and all(f.isdigit() for f in fields), "raw game encoding")
        i, episode, points, frames, steps, cap = map(int, fields)
        require(
            i == lane
            and episode == 0
            and points <= 864
            and 1 <= steps <= 36000
            and 0 <= 3 * steps - frames <= 2
            and (cap == 0 or (cap == 1 and steps == 36000)),
            "invalid or permuted raw game",
        )
        total += points
        decisions += steps
        truncated += cap
    require(
        total == row["score"] * 1024 == result["score"] * 1024
        and row["decisions"] == decisions
        and row["truncated"] == truncated,
        "raw score or workload mismatch",
    )
    return (end - start, total, export, games)


def raw_pairs(rows, order):
    require(
        len(rows) == 200 and len(order) == 100 and len({p["seed"] for p in order}) == 100,
        "100 distinct final pairs required",
    )
    require(len({Path(r["folder"]).resolve() for r in rows}) == 200, "reused trial directory")
    pairs = []
    for i, plan in enumerate(order):
        if i % 10 == 0:
            require(
                sum(p["first"] == "baseline" for p in order[i : i + 10]) == 5, "unbalanced holdout block"
            )
        seed = plan["seed"]
        require(type(seed) is int and 1100000000 <= seed <= 2099999999, "not a sealed seed")
        first = plan["first"]
        require(first in ("baseline", "candidate"), "unknown arm")
        second = "baseline" if first == "candidate" else "candidate"
        two = {
            first: raw_record(rows[2 * i], seed, first),
            second: raw_record(rows[2 * i + 1], seed, second),
        }
        pairs.append((two["baseline"], two["candidate"]))
    return pairs


def quantile(values, bp, unit=1):
    """Interpolate with an integer numerator before converting to display units."""
    a = sorted(values)
    index, remainder = divmod((len(a) - 1) * bp, 10000)
    low = a[index]
    return (low * 10000 + (a[index + 1] - low) * remainder if remainder else low * 10000) / (10000 * unit)


def summary(values, unit):
    return dict(
        n=len(values),
        mean=sum(values) / (len(values) * unit),
        p10=quantile(values, 1000, unit),
        median=quantile(values, 5000, unit),
        p90=quantile(values, 9000, unit),
        p95=quantile(values, 9500, unit),
        minimum=min(values) / unit,
        worst=max(values) / unit,
    )


def twice_median_100(sample):
    sample.sort()
    return sample[49] + sample[50]


def interval(values, unit):
    return [quantile(values, bp, unit) for bp in (250, 9750)]


def independent(pairs):
    require(len(pairs) == 100, "unavailable paired estimator")
    latencies = [y[0] for x, y in pairs]
    savings = [x[0] - y[0] for x, y in pairs]
    changes = [y[1] - x[1] for x, y in pairs]
    exact = all(x[1:] == y[1:] for x, y in pairs)
    by_arm = {}
    for k, name in enumerate(("baseline", "candidate")):
        points = [xy[k][1] for xy in pairs]
        by_arm[name] = dict(
            latency_ms=summary([xy[k][0] for xy in pairs], 1000000),
            points=summary(points, 1024),
            successes=sum(s >= 716800 for s in points),
        )
    rng = random.Random(7274609)
    times, saved, diffs = [], [], []
    for _ in range(20000):
        indices = [rng.randrange(100) for _ in range(100)]
        times.append(twice_median_100([latencies[k] for k in indices]))
        saved.append(twice_median_100([savings[k] for k in indices]))
        diffs.append(sum(changes[k] for k in indices))
    boot = dict(
        draws=20000,
        unit="paired training seed",
        upper95_ms=quantile(times, 9500, 2000000),
        lower95_delta_points=quantile(diffs, 500, 102400),
        mean_delta_points=sum(changes) / 102400,
        median_saving_ms=quantile(savings, 5000, 1000000),
        lower95_saving_ms=quantile(saved, 500, 2000000),
    )
    descriptive = dict(
        median_ms=interval(times, 2000000),
        paired_median_saving_ms=interval(saved, 2000000),
        paired_mean_score_difference=interval(diffs, 102400),
    )
    left, right = by_arm["baseline"], by_arm["candidate"]
    perfect = right["successes"] == 100
    quality = perfect and (
        exact
        or (
            boot["lower95_delta_points"] >= 0
            and right["points"]["p10"] >= left["points"]["p10"]
            and right["successes"] >= left["successes"]
        )
    )
    targets = {}
    for ms in (500, 400, 300):
        mid = right["latency_ms"]["median"] < ms
        speed = mid and boot["upper95_ms"] < ms
        joint = sum(y[0] < ms * 1000000 and y[1] >= 716800 for x, y in pairs) / 100
        targets[str(ms)] = dict(
            median=mid, median_only=mid and not speed, speed=speed, joint=joint, eligible=speed and quality
        )
    equivalent = by_arm | dict(
        bootstrap=boot,
        quality=quality,
        exact=exact,
        targets=targets,
        passed=targets["500"]["eligible"],
        speed=targets["500"]["speed"],
        pairs=100,
        complete=True,
        final=True,
        failures=[],
        severity="complete",
        quality_label="below 700"
        if not perfect
        else "identical"
        if exact
        else "zero-loss supported"
        if quality
        else "quality unproven",
    )
    return dict(comparison=equivalent, two_sided_95=descriptive, ordered_pair_sha256=digest(pairs))


def agree(expected, observed, label="holdout"):
    if isinstance(expected, dict):
        require(
            isinstance(observed, dict) and expected.keys() == observed.keys(),
            f"different fields at {label}",
        )
        for name, value in expected.items():
            agree(value, observed[name], label + "." + name)
    elif type(expected) is float:
        require(
            type(observed) in (int, float) and math.isclose(expected, observed, rel_tol=0, abs_tol=1e-8),
            f"independent estimate differs at {label}",
        )
    else:
        require(
            type(expected) is type(observed) and expected == observed,
            f"independent decision differs at {label}",
        )


def adjudicate(rows, order, primary):
    if primary.get("complete") is not True:
        return dict(verified=False, reason="Incomplete holdout. No estimation or replacement.")
    try:
        receipt = independent(raw_pairs(rows, order))
        agree(receipt["comparison"], primary)
        return receipt | dict(verified=True)
    except (
        ValueError,
        KeyError,
        TypeError,
        OverflowError,
        IndexError,
        OSError,
        zlib.error,
        EOFError,
    ) as exc:
        return dict(verified=False, reason=f"{type(exc).__name__} in independent statistics. {exc}")

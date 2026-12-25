"""How a verdict is reached. Pure functions of recorded launches and a frozen plan.

One launch is a fresh pair of processes, one per arm, on the same fresh inputs. The unit of
replication is the launch, never the batch: batches inside a process share its memory layout,
so counting them would make intervals far too narrow.

A launch row: {"warm": [[baseline_ns, candidate_ns], ...], "cold": [baseline_ns, candidate_ns],
"empty": [ns, ...], "errors": {"baseline": e, "candidate": e} or None, "fault": None or text, "contaminated": bool}
"""

from __future__ import annotations

import math
import statistics as st

SUPPORTED, REFUTED, INCONCLUSIVE = "supported", "refuted", "inconclusive"
LEVEL = 0.05  # false discovery rate over the life of the laboratory, and the level of every bound


# Student's t without SciPy

def _beta_cf(a: float, b: float, x: float) -> float:
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 500):
        for top in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)), -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 + top * d
            c = 1 + top / c
            d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            c = c if abs(c) > 1e-300 else 1e-300
            h *= d * c
        if abs(d * c - 1) < 1e-14:
            break
    return h


def _beta_inc(a: float, b: float, x: float) -> float:
    if x <= 0 or x >= 1:
        return float(x >= 1)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    return front * _beta_cf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - front * _beta_cf(b, a, 1 - x) / b


def t_upper_tail(t: float, df: float) -> float:
    """P(T > t)."""
    p = 0.5 * _beta_inc(df / 2, 0.5, df / (df + t * t))
    return p if t >= 0 else 1 - p


def t_quantile(p: float, df: float) -> float:
    """The t with P(T > t) = p, by bisection."""
    low, high = 0.0, 1.0
    if p > 0.5:
        return -t_quantile(1 - p, df)
    while t_upper_tail(high, df) > p:
        high *= 2
    for _ in range(200):
        mid = (low + high) / 2
        low, high = (mid, high) if t_upper_tail(mid, df) > p else (low, mid)
    return high


def one_sample(values: list[float], null: float = 0.0, level: float = LEVEL) -> dict:
    """Mean with one-sided bounds, and p for mean > null."""
    n, mean = len(values), st.fmean(values)
    se = st.stdev(values) / math.sqrt(n) if n > 1 else math.inf
    if se == 0:  # identical values carry no estimate of their own spread
        se = max(abs(mean), 1e-12) * 1e-9
    half = t_quantile(level, n - 1) * se if n > 1 else math.inf
    p = t_upper_tail((mean - null) / se, n - 1) if n > 1 else 1.0
    return {"n": n, "mean": mean, "low": mean - half, "high": mean + half, "p": p}


# Multiple testing

def gamma(i: int) -> float:
    """Weights that sum to one over an endless sequence of tests, i = 1, 2, ..."""
    return i**-1.6 / 2.2857656659  # zeta(1.6)


def test_level(index: int, discoveries: int, level: float = LEVEL) -> float:
    """LOND (Javanmard and Montanari). Controls the false discovery rate over every confirmatory
    test the laboratory ever runs, without knowing how many there will be. A discovery raises
    the level of later tests. A failure uses its share up for good."""
    return level * gamma(index) * (discoveries + 1)


# Verdicts

MOST_SHARED = 0.5  # of the faster arm's time. Beyond that the difference is mostly noise


def shared_cost(rows: list[dict]) -> float:
    """Nanoseconds that a batch spends on being asked for and not on the work. This is the least that any
    empty request took in the whole experiment, because taking out too much would exaggerate every
    speedup and taking out too little only hides some of it."""
    return min((ns for r in rows for ns in r.get("empty") or ()), default=0)


def measurable(row: dict, shared: float) -> bool:
    """Whether a launch's batches are long enough for the shared cost to be taken out."""
    return shared <= MOST_SHARED * min(st.median(b[i] for b in row["warm"]) for i in (0, 1))


def launch_effect(row: dict, shared: float = 0) -> float:
    """log(baseline time / candidate time) for one launch, without the cost that both share: the median over
    its interleaved blocks."""
    return st.median(math.log(max(a - shared, 1) / max(b - shared, 1)) for a, b in row["warm"])


def summarize(rows: list[dict], accept: dict) -> dict:
    """Every number a verdict uses, as plain ratios. A launch whose timing was disturbed by another
    program, by the limits fixed in the plan, or whose batches were too short, leaves the timing and
    stays in the correctness checks."""
    shared = shared_cost(rows)
    clean = [r for r in rows if not r["contaminated"] and not r["fault"] and measurable(r, shared)]
    need = math.log(accept["min_speedup"])
    out = {"launches": len(rows), "clean": len(clean), "faults": [r["fault"] for r in rows if r["fault"]]}
    if len(clean) > 1:
        warm = one_sample([launch_effect(r, shared) for r in clean], need)
        cold = one_sample([math.log(r["cold"][0] / r["cold"][1]) for r in clean])
        out["speedup"] = {"estimate": math.exp(warm["mean"]), "low": math.exp(warm["low"]), "high": math.exp(warm["high"]), "p": warm["p"]}
        out["cold_speedup"] = {"estimate": math.exp(cold["mean"]), "low": math.exp(cold["low"]), "high": math.exp(cold["high"])}
        out["shared_ms"] = shared / 1e6
        out["seconds_per_batch"] = {arm: st.median(b[i] for r in clean for b in r["warm"]) / 1e9 for i, arm in enumerate(("baseline", "candidate"))}
    scored = [r["errors"] for r in rows if r.get("errors")]
    if scored:
        # Two limits: the worst case in rounding units, and typical error against the baseline's.
        out["worst_error"] = {arm: max(e[arm]["worst"] for e in scored) for arm in ("baseline", "candidate")}
        if len(scored) > 1:
            ratio = one_sample([math.log(max(e["candidate"]["rms"], FLOOR) / max(e["baseline"]["rms"], FLOOR)) for e in scored])
            out["error_ratio"] = {k: math.exp(ratio[f]) for k, f in (("estimate", "mean"), ("low", "low"), ("high", "high"))}
    return out


FLOOR = 1e-3  # in units of u * sum|a||b| (reference.c): below this an arm is exact for every purpose here


def decide(rows: list[dict], accept: dict, alpha: float) -> tuple[str, str, dict]:
    """The verdict on one confirmatory experiment.

    supported     the speedup exceeds the declared minimum at this test's level, and correctness holds
    refuted       a wrong or crashed candidate, proven harm to accuracy, a proven cold regression, or a
                  speedup shown to be below the declared minimum
    inconclusive  anything else, including accuracy that is merely not shown to be worse"""
    s = summarize(rows, accept)
    if s["faults"]:
        return REFUTED, f"candidate failed in {len(s['faults'])} of {s['launches']} launches: {s['faults'][0]}", s
    if s.get("worst_error") and s["worst_error"]["candidate"] > accept["max_error"]:
        return REFUTED, f"worst error is {s['worst_error']['candidate']:.3g} rounding units, the limit is {accept['max_error']:g}", s
    if "error_ratio" in s and s["error_ratio"]["low"] > accept["max_error_ratio"]:
        return REFUTED, f"typical error is {s['error_ratio']['estimate']:.3g} times the baseline's, the limit is {accept['max_error_ratio']:g}", s
    if "error_ratio" in s and s["error_ratio"]["high"] > accept["max_error_ratio"]:
        return INCONCLUSIVE, f"accuracy is not shown to be non-inferior: up to {s['error_ratio']['high']:.3g} times the baseline's error", s
    needed = math.ceil(0.75 * accept["launches"])
    if s["clean"] < max(needed, 5):
        return INCONCLUSIVE, f"{s['clean']} undisturbed launches of the {max(needed, 5)} needed", s
    if s["cold_speedup"]["high"] < accept["min_cold_speedup"]:
        return REFUTED, f"the first call is slower: at most {s['cold_speedup']['high']:.3g} of the baseline's speed", s
    if s["speedup"]["p"] <= alpha:
        return SUPPORTED, f"{s['speedup']['estimate']:.4g} times as fast, at least {s['speedup']['low']:.4g}", s
    if s["speedup"]["high"] < accept["min_speedup"]:
        return REFUTED, f"at most {s['speedup']['high']:.4g} times as fast, {accept['min_speedup']:g} was predicted", s
    return INCONCLUSIVE, f"between {s['speedup']['low']:.4g} and {s['speedup']['high']:.4g} times as fast, {accept['min_speedup']:g} was predicted", s


def equivalent(rows: list[dict], margin: float) -> tuple[bool, dict]:
    """Two one-sided tests. True only if the arms are shown to differ by less than the margin."""
    shared = shared_cost(rows)
    clean = [r for r in rows if not r["contaminated"] and not r["fault"] and measurable(r, shared)]
    if len(clean) < 5:
        return False, {"clean": len(clean)}
    e = one_sample([launch_effect(r, shared) for r in clean])
    limit = math.log(1 + margin)
    return -limit < e["low"] and e["high"] < limit, {"clean": len(clean), "low": math.exp(e["low"]), "high": math.exp(e["high"]), "margin": margin}

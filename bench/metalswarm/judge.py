"""Decision rules. Pure functions of recorded rows, so a verdict can be recomputed from raw files.

A row is one launch: {"arm", "seed", "ok", "score", "train_s", "verify_s", "total_s", "sps",
"mpw_sha256", "episode_sha256", "contaminated"}. A launch that crashed, hung or went nonfinite
has ok false. It scores zero and stays in every count.
"""

from __future__ import annotations

import math
import random
import statistics as st

TARGET, TAIL = 700.0, 800.0
# Points of mean score a faster recipe may lose. The owner's decision of 2026-12-25: none at all. So a
# change that alters any policy has to show a score at least as good, and "no loss detected" is not enough.
SCORE_MARGIN = 0.0
# Misses among 247 archived seeds of the unchanged recipe, M4 Mac mini (ledger, ppo agent).
ARCHIVED_RATE = {TARGET: 4 / 247, TAIL: 22 / 247}
DRAWS = 10_000

# The quantity each objective is judged on, and its sign: +1 when smaller is better.
METRIC = {"time_to_700": ("total_s", 1), "throughput": ("sps", -1), "utilization": ("total_s", 1)}


def pairs(rows: list[dict]) -> list[tuple[dict, dict]]:
    by: dict[int, dict] = {}
    for r in rows:
        by.setdefault(r["seed"], {})[r["arm"]] = r
    return [(p["control"], p["candidate"]) for _, p in sorted(by.items()) if len(p) == 2]


def bootstrap(values: list[float], stat, seed: int = 20261224) -> list[float]:
    rng = random.Random(seed)
    return sorted(stat(rng.choices(values, k=len(values))) for _ in range(DRAWS))


def lower(dist: list[float], alpha: float) -> float:
    return dist[max(0, math.floor(alpha * len(dist)) - 1)]


def upper(dist: list[float], alpha: float) -> float:
    return dist[min(len(dist) - 1, math.ceil((1 - alpha) * len(dist)))]


def binom_pmf(n: int, p: float) -> list[float]:
    return [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]


def excess_limit(n: int, rate: float, alpha: float = 0.05) -> int:
    """Smallest excess of candidate misses over control misses that two identical
    recipes, each missing at `rate`, reach with probability at most alpha."""
    pmf = binom_pmf(n, rate)
    for k in range(1, n + 1):
        if sum(pmf[a] * pmf[b] for b in range(n + 1 - k) for a in range(b + k, n + 1)) <= alpha:
            return k
    return n + 1


def describe(rows: list[dict], objective: str = "time_to_700", alpha: float = 0.05) -> dict:
    """Every number a verdict uses. Timing drops pairs that shared the GPU with
    another process, by a rule fixed before the run. Scores never drop a pair."""
    ps, (key, sign) = pairs(rows), METRIC[objective]
    score = [((b["score"] if b["ok"] else 0.0) - (a["score"] if a["ok"] else 0.0)) for a, b in ps]
    timed = [(a, b) for a, b in ps if a["ok"] and b["ok"] and not a["contaminated"] and not b["contaminated"]]
    gain = [sign * (a[key] - b[key]) for a, b in timed]
    out = {"pairs": len(ps), "timed_pairs": len(timed), "metric": key,
           "failed": {arm: sum(not p[i]["ok"] for p in ps) for i, arm in enumerate(("control", "candidate"))},
           "misses": {}, "excess_limit": {}}
    for limit in (TARGET, TAIL):
        out["misses"][str(int(limit))] = [sum(not p[i]["ok"] or p[i]["score"] < limit for p in ps) for i in (0, 1)]
        out["excess_limit"][str(int(limit))] = excess_limit(len(ps), ARCHIVED_RATE[limit]) if ps else 1
    if score:
        d = bootstrap(score, st.fmean)
        out["score_diff"] = {"mean": st.fmean(score), "low": lower(d, 0.05), "high": upper(d, 0.05)}
    if gain:
        d = bootstrap(gain, st.median)
        out["gain"] = {"median": st.median(gain), "low": lower(d, alpha / 2), "high": upper(d, alpha / 2)}
        out["median"] = {arm: st.median(p[i][key] for p in timed) for i, arm in enumerate(("control", "candidate"))}
    return out


def planned(count: int) -> int:
    """Clean pairs a stage needs before its timing means anything: three quarters of the plan."""
    return math.ceil(0.75 * count)


def broken(rows: list[dict], exact: bool) -> str | None:
    """Conditions that reject at once, at any sample size."""
    for a, b in pairs(rows):
        if a["ok"] and not b["ok"]:
            return f"seed {b['seed']}: candidate launch failed where control finished: {b.get('error', 'unknown')}"
        if exact and a["ok"] and b["ok"]:
            for key in ("mpw_sha256", "episode_sha256"):
                if a[key] != b[key]:
                    return f"seed {b['seed']}: claimed exact, but {key} differs"
    return None


def excess(d: dict) -> str | None:
    for limit, (control, candidate) in d["misses"].items():
        if candidate - control >= d["excess_limit"][limit]:
            return (f"{candidate} candidate seeds below {limit} against {control} for control, "
                    f"limit {d['excess_limit'][limit]} more")
    return None


def screen(rows, hypothesis: dict, floor: float, needed: int) -> tuple[str, str, dict]:
    """Drops what is demonstrably worse or too small to matter. Never accepts.
    `floor` is the smallest useful gain in the metric's own unit."""
    objective, exact = hypothesis["objective"], hypothesis["semantics"] == "exact"
    if why := broken(rows, exact):
        return "rejected", why, describe(rows, objective)
    d = describe(rows, objective, alpha=0.2)
    if why := excess(d):
        return "rejected", why, d
    if d["score_diff"]["high"] < -SCORE_MARGIN:
        return "rejected", "the score is shown to be lower", d
    if d["timed_pairs"] < needed:
        return "inconclusive", f"{d['timed_pairs']} usable timing pairs of {needed}", d
    if d["gain"]["high"] < floor:
        return "rejected", "even the optimistic bound of the gain is below the useful minimum", d
    return "advance", "not ruled out", d


def confirm(rows, hypothesis: dict, floor: float, alpha: float, needed: int) -> tuple[str, str, dict]:
    """Fresh seeds only. Passing needs a real gain and a score shown not to be lower. An `exact` claim
    shows that with identical policies, whose difference is zero in every pair."""
    objective, exact = hypothesis["objective"], hypothesis["semantics"] == "exact"
    if why := broken(rows, exact):
        return "rejected", why, describe(rows, objective)
    d = describe(rows, objective, alpha)
    if why := excess(d):
        return "rejected", why, d
    if d["timed_pairs"] < needed:
        return "inconclusive", f"{d['timed_pairs']} usable timing pairs of {needed}", d
    if d["score_diff"]["low"] < -SCORE_MARGIN:
        return "rejected", "cannot rule out a loss of score", d
    if d["gain"]["low"] <= 0:
        return "rejected", "the gain's interval includes zero", d
    if d["gain"]["median"] < floor:
        return "rejected", "the median gain is below the useful minimum", d
    return "passed", "gain confirmed on fresh seeds, and the score is shown not to be lower", d


def cold(rows, objective: str, needed: int) -> tuple[str, str, dict]:
    """First launches of fresh builds. Rejects a warm gain bought with a slower first launch."""
    d = describe(rows, objective, alpha=0.2)
    if why := broken(rows, False):
        return "rejected", why, d
    if d["timed_pairs"] < needed:
        return "inconclusive", f"{d['timed_pairs']} usable cold pairs of {needed}", d
    if d["gain"]["high"] < 0:
        return "rejected", "cold launches got slower", d
    return "passed", "no cold regression detected", d


def aa(rows, limit: float, needed: int) -> tuple[str, str, dict]:
    """Control against an independent build of itself. The harness must see nothing."""
    d = describe(rows, "time_to_700")
    if why := broken(rows, exact=True):
        return "failed", why, d
    if d["timed_pairs"] < needed:
        return "inconclusive", f"{d['timed_pairs']} usable timing pairs of {needed}", d
    g = d["gain"]
    if abs(g["median"]) > limit and (g["low"] > 0 or g["high"] < 0):
        return "failed", "two builds of the same source differ in time", d
    return "passed", "two builds of the same source agree", d

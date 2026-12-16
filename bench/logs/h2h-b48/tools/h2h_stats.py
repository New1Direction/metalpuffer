#!/usr/bin/env python3
"""Small statistics library for the head-to-head study (pure Python: no numpy on this machine).

Seeds are the units: every test here takes one value per training seed.
"""
import math
import random
import statistics
from itertools import product


# ---------- distributions ----------

def _betacf(a: float, b: float, x: float) -> float:
    fpmin, eps = 1e-300, 3e-16
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > fpmin else fpmin)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    tail = 0.5 * betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail


def t_ppf(p: float, df: float) -> float:
    lo, hi = -60.0, 60.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if t_cdf(mid, df) < p else (lo, mid)
    return 0.5 * (lo + hi)


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if norm_cdf(mid) < p else (lo, mid)
    return 0.5 * (lo + hi)


# ---------- tests on one value per seed (H0: centred at 0) ----------

# The data are measurements with at most 6 decimals (scores have 3). Differences computed in binary floating point
# carry noise near 1e-16, which would turn an exact 0 into a sign and split equal values into different ranks, so
# zero and tie checks round to this many decimals first.
TIE_DECIMALS = 9


def snapped(d: list[float]) -> list[float]:
    return [round(x, TIE_DECIMALS) for x in d]

def signflip_p(d: list[float], n_mc: int = 200_000, seed: int = 12345) -> float:
    """Two-sided sign-flip permutation p for mean(d) = 0. Exact up to 20 values, Monte Carlo beyond."""
    n, total = len(d), sum(d)
    obs = abs(total) - 1e-12
    if n <= 20:
        hits = sum(1 for signs in product((1.0, -1.0), repeat=n)
                   if abs(sum(s * x for s, x in zip(signs, d))) >= obs)
        return hits / 2 ** n
    tables = []
    for start in range(0, n, 12):  # sum over set bits, 12 values per lookup table
        chunk = d[start:start + 12]
        table = [0.0] * (1 << len(chunk))
        for mask in range(1, 1 << len(chunk)):
            low = mask & -mask
            table[mask] = table[mask ^ low] + chunk[low.bit_length() - 1]
        tables.append((len(chunk), table))
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_mc):
        s = 0.0
        for k, table in tables:
            s += table[rng.getrandbits(k)]
        if abs(2.0 * s - total) >= obs:
            hits += 1
    return (hits + 1) / (n_mc + 1)


def signed_ranks(d: list[float]) -> list[float]:
    nz = [x for x in snapped(d) if x != 0.0]
    order = sorted(range(len(nz)), key=lambda i: abs(nz[i]))
    ranks = [0.0] * len(nz)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(nz[order[j + 1]]) == abs(nz[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return [math.copysign(r, x) for r, x in zip(ranks, nz)]


def wilcoxon_p(d: list[float], n_mc: int = 200_000) -> float:
    return signflip_p(signed_ranks(d), n_mc, seed=777)


def sign_test_p(d: list[float]) -> tuple[int, int, float]:
    d = snapped(d)
    pos, n = sum(1 for x in d if x > 0), sum(1 for x in d if x != 0)
    k = min(pos, n - pos)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return pos, n, p


def t_test(d: list[float]) -> tuple[float, float, tuple[float, float]]:
    n, m, sd = len(d), statistics.fmean(d), statistics.stdev(d)
    se = sd / math.sqrt(n)
    t = m / se if se > 0 else math.inf
    p = 2.0 * (1.0 - t_cdf(abs(t), n - 1))
    q = t_ppf(0.975, n - 1)
    return t, p, (m - q * se, m + q * se)


def bca_ci(x: list[float], n_boot: int = 100_000, alpha: float = 0.05, seed: int = 2024) -> tuple[float, float]:
    """BCa bootstrap CI of the mean, resampling seeds."""
    n, m = len(x), statistics.fmean(x)
    rng = random.Random(seed)
    boots = sorted(math.fsum(rng.choices(x, k=n)) / n for _ in range(n_boot))
    below = sum(1 for b in boots if b < m) + 0.5 * sum(1 for b in boots if b == m)
    z0 = norm_ppf(min(max(below / n_boot, 1e-9), 1 - 1e-9))
    jack = [(math.fsum(x) - xi) / (n - 1) for xi in x]
    jm = statistics.fmean(jack)
    num = sum((jm - j) ** 3 for j in jack)
    den = 6.0 * sum((jm - j) ** 2 for j in jack) ** 1.5
    a = num / den if den > 0 else 0.0

    def pick(q: float) -> float:
        z = norm_ppf(q)
        adj = norm_cdf(z0 + (z0 + z) / (1.0 - a * (z0 + z)))
        return boots[min(n_boot - 1, max(0, int(adj * n_boot)))]
    return pick(alpha / 2.0), pick(1.0 - alpha / 2.0)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def summarize_paired(d: list[float], n_mc: int = 200_000) -> dict:
    """Everything the report quotes for one set of per-seed differences (H0: centred at 0)."""
    t, p_t, ci_t = t_test(d)
    pos, nz, p_sign = sign_test_p(d)
    return {"n": len(d), "mean": statistics.fmean(d), "sd": statistics.stdev(d), "median": statistics.median(d),
            "p_signflip": signflip_p(d, n_mc), "p_t": p_t, "t": t, "ci_t": ci_t, "ci_bca": bca_ci(d),
            "p_wilcoxon": wilcoxon_p(d, n_mc), "n_pos": pos, "n_nonzero": nz, "p_sign": p_sign}


def score_to_elo(s: float) -> float:
    s = min(max(s, 1e-9), 1 - 1e-9)
    return 400.0 * math.log10(s / (1.0 - s))


# ---------- Bradley-Terry ----------

def bradley_terry(agents: list[str], pair_scores: dict, iters: int = 20000, tol: float = 1e-12) -> dict:
    """MLE ratings (Hunter's MM algorithm). pair_scores[(a, b)] = (a's score with draws as half, games)."""
    wins = {a: 0.0 for a in agents}
    nbrs = {a: [] for a in agents}
    for (a, b), (s, n) in pair_scores.items():
        wins[a] += s * n
        wins[b] += (1.0 - s) * n
        nbrs[a].append((b, n))
        nbrs[b].append((a, n))
    r = {a: 1.0 for a in agents}
    for _ in range(iters):
        new = {a: wins[a] / sum(n / (r[a] + r[b]) for b, n in nbrs[a]) for a in agents}
        g = math.exp(statistics.fmean(math.log(v) for v in new.values()))
        new = {a: v / g for a, v in new.items()}
        delta = max(abs(math.log(new[a] / r[a])) for a in agents)
        r = new
        if delta < tol:
            break
    return {a: 400.0 * math.log10(v) for a, v in r.items()}


if __name__ == "__main__":  # self-checks against known values
    assert abs(t_ppf(0.975, 47) - 2.01174) < 1e-4, t_ppf(0.975, 47)
    assert abs(t_ppf(0.975, 11) - 2.20099) < 1e-4, t_ppf(0.975, 11)
    assert abs(norm_ppf(0.975) - 1.959964) < 1e-5
    pilot = [66, -420, -7, 8, -545, -17, -19, -4, -47, -204, -398, -401]
    assert abs(signflip_p(pilot) - 0.025390625) < 1e-12
    assert sign_test_p(pilot)[2] == 2 * (1 + 12 + 66) / 4096
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    print("pilot (12 seeds):", {k: (round(v, 4) if isinstance(v, float) else v)
                                for k, v in summarize_paired([float(x) for x in pilot]).items()})
    ratings = bradley_terry(["a", "b"], {("a", "b"): (0.75, 100)})
    assert abs((ratings["a"] - ratings["b"]) - score_to_elo(0.75)) < 1e-6
    print("self-checks passed")

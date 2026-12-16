"""Dependency-free statistics for the cross-platform benchmark analysis.

Python 3.10+ standard library only; this module never imports numpy or scipy. The numeric core
(betainc and its continued fraction, t_cdf, t_ppf, norm_cdf, norm_ppf, snapped() with TIE_DECIMALS = 9,
signed ranks, the Wilcoxon, sign and sign-flip tests, the BCa interval and Holm's method) was adapted
from the frozen head-to-head study bench/logs/h2h-b48/tools/h2h_stats.py.

Conventions
- Pure functions: inputs are sequences of floats and are never mutated.
- Empty input, too few values, None, NaN, +-inf, non-numbers, a bad alpha and bad margins raise
  ValueError. Missing values are never dropped silently: call drop_missing(x) -> (clean, n_missing) and
  report n_missing. Output never contains NaN, except describe()'s sd and se when n == 1.
- Tests are two-sided unless a docstring says otherwise. Two-sample effects and statistics are y minus x;
  only mann_whitney's u counts the pairs that x wins, as scipy does.
- Randomized routines take seed= (an int) and draw only from their own random.Random(seed).
- Ties and rounding: the data carry at most 6 decimals, but binary floating point adds noise near 1e-16
  (0.1 + 0.2 - 0.3 == 5.6e-17). Before ranking values, or deciding that a difference, a spread or a
  statistic is zero, values are rounded to TIE_DECIMALS decimals by snapped(), so such noise counts as
  a tie or a zero. Estimates (means, SDs, medians) use the raw values.
- Time to event: for time-to-threshold data, events[i] = 1 means run i reached the threshold at times[i]
  and 0 means it was censored at its budget, so "survival" S(t) is the probability of not yet having
  reached the threshold by time t.
"""

import math
import random
import statistics
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Sequence
from itertools import accumulate, groupby
from typing import SupportsFloat, SupportsIndex

TIE_DECIMALS = 9  # tie and zero decisions round to this many decimals (see the module docstring)
PERMUTATION_TOLERANCE = 1e-12  # a permuted |stat| >= |observed| - this counts as extreme
FISHER_RELATIVE_TOLERANCE = 1e-7  # tables this close to the observed probability count (R's rule)
MWU_EXACT_MAX_N = 30
KS_EXACT_MAX_CELLS = 10_000  # exact KS when nx * ny <= this
WILCOXON_EXACT_MAX_N = 25
SIGNFLIP_EXACT_MAX_N = 30
_SIGNFLIP_CHUNK = 12  # values per lookup table in the Monte Carlo sign-flip test
_BETACF_MAX_ITER = 10_000
_BETACF_EPS = 3e-16
_TINY = 1e-300
_BISECT_MAX_STEPS = 2_000
_MISSING_HINT = "; missing values are never dropped silently: call drop_missing() first"

Floats = Sequence[float]
Stat = Callable[[list[float]], float]


# ---------- validation ----------
def _items(x: object, name: str) -> list:
    if x is None or isinstance(x, (str, bytes)) or not isinstance(x, Iterable):
        raise ValueError(f"{name} must be a sequence of numbers, got {x!r}")
    return list(x)


def _number(v: object, where: str, hint: str = "", allow_nan: bool = False) -> float:
    """v as a float; ValueError for None, non-numbers and +-inf, and for NaN unless allow_nan."""
    if v is None or isinstance(v, (bool, str, bytes)) or not isinstance(v, SupportsFloat):
        raise ValueError(f"{where} is None{hint}" if v is None else f"{where} is not a number: {v!r}")
    try:
        f = float(v)
    except (OverflowError, TypeError, ValueError):  # e.g. 10**400, or Decimal("sNaN")
        raise ValueError(f"{where} is not a finite float: {v!r}") from None
    if math.isnan(f) and not allow_nan:
        raise ValueError(f"{where} is NaN{hint}")
    if math.isinf(f):
        raise ValueError(f"{where} is infinite")
    return f


def _values(x: Floats, name: str = "x", min_n: int = 1) -> list[float]:
    """A new list of the finite floats in x; ValueError for a bad value or fewer than min_n values."""
    out = [_number(v, f"{name}[{i}]", _MISSING_HINT) for i, v in enumerate(_items(x, name))]
    if len(out) < min_n:
        raise ValueError(f"{name} is empty" if not out else f"{name} needs at least {min_n} values, got {len(out)}")
    return out


def _count(v: object, name: str, minimum: int = 0) -> int:
    """v as an int >= minimum (Python ints or integer-like objects such as numpy ints)."""
    if isinstance(v, bool) or not isinstance(v, SupportsIndex) or v.__index__() < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {v!r}")
    return v.__index__()


def _alpha(alpha: object, upper: float = 1.0) -> float:
    a = _number(alpha, "alpha")
    if not 0.0 < a < upper:
        raise ValueError(f"alpha must be in (0, {upper:g}), got {alpha!r}")
    return a


def _rng(seed: object) -> random.Random:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int so results are reproducible, got {seed!r}")
    return random.Random(seed)


def _apply(stat: Callable[..., float], *samples: list[float]) -> float:
    """stat(*samples) as a finite float; ValueError otherwise."""
    return _number(stat(*samples), "stat result")


def drop_missing(x: Sequence[float | None]) -> tuple[list[float], int]:
    """(clean, n_missing): x without its None and NaN entries, in order, and their count; the only place missing
    values are removed. +-inf and non-numbers are bad values, not missing ones: they raise ValueError."""
    floats = [math.nan if v is None else _number(v, f"x[{i}]", allow_nan=True) for i, v in enumerate(_items(x, "x"))]
    clean = [f for f in floats if not math.isnan(f)]
    return clean, len(floats) - len(clean)


def snapped(x: Floats) -> list[float]:
    """x rounded to TIE_DECIMALS decimals (-0.0 made 0.0) for tie and zero decisions: 0.1 + 0.2 - 0.3 -> 0.0."""
    return [round(v, TIE_DECIMALS) + 0.0 for v in _values(x, min_n=0)]


def _is_constant(xs: list[float]) -> bool:
    """True if every value is equal after snapping, so float noise is not mistaken for spread."""
    return len(set(snapped(xs))) <= 1


def _is_zero(v: float) -> bool:
    return round(v, TIE_DECIMALS) == 0.0


def _mean(xs: list[float]) -> float:
    return math.fsum(xs) / len(xs)


def _ss(xs: list[float]) -> float:
    """Sum of squared deviations from the mean (corrected two-pass algorithm)."""
    m = _mean(xs)
    dev = [v - m for v in xs]
    return max(0.0, math.fsum(e * e for e in dev) - math.fsum(dev) ** 2 / len(xs))


def _var(xs: list[float]) -> float:
    return _ss(xs) / (len(xs) - 1)


# ---------- distributions ----------
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (modified Lentz, Numerical Recipes 6.4)."""
    def _nonzero(v: float) -> float:
        return v if abs(v) > _TINY else _TINY
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 / _nonzero(1.0 - qab * x / qap)
    h = d
    for m in range(1, _BETACF_MAX_ITER):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 / _nonzero(1.0 + aa * d)
            c = _nonzero(1.0 + aa / c)
            h *= d * c
        if abs(d * c - 1.0) < _BETACF_EPS:
            return h
    raise ArithmeticError(f"betainc({a}, {b}, {x}) did not converge")


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for a, b > 0."""
    if not (a > 0 and b > 0):
        raise ValueError(f"betainc needs a > 0 and b > 0, got a={a}, b={b}")
    if x <= 0.0 or x >= 1.0:
        return 0.0 if x <= 0.0 else 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _t_sf(t: float, df: float) -> float:
    """P(T >= t) for Student's t with df degrees of freedom."""
    tail = 0.5 * betainc(df / 2.0, 0.5, df / (df + t * t))
    return tail if t > 0 else 1.0 - tail


def _t_two_sided_p(t: float, df: float) -> float:
    """P(|T| >= |t|), computed without cancellation."""
    return min(1.0, betainc(df / 2.0, 0.5, df / (df + t * t)))


def t_cdf(t: float, df: float) -> float:
    """Student's t CDF with df > 0 degrees of freedom."""
    return _t_sf(-t, df)


def _bisect(below_root: Callable[[float], bool], lo: float, hi: float) -> float:
    """The point in [lo, hi] where below_root turns from True to False, to float precision."""
    for _ in range(_BISECT_MAX_STEPS):
        mid = 0.5 * (lo + hi)
        if not lo < mid < hi:
            break
        lo, hi = (mid, hi) if below_root(mid) else (lo, mid)
    return 0.5 * (lo + hi)


def t_ppf(p: float, df: float) -> float:
    """Student's t quantile (0 < p < 1, df > 0), by bisection on the upper tail."""
    if not (0.0 < p < 1.0 and df > 0):
        raise ValueError(f"t_ppf needs 0 < p < 1 and df > 0, got p={p}, df={df}")
    if p == 0.5:
        return 0.0
    tail, hi = min(p, 1.0 - p), 1.0
    while _t_sf(hi, df) > tail:
        hi *= 2.0
    t = _bisect(lambda v: _t_sf(v, df) > tail, 0.0, hi)
    return t if p > 0.5 else -t


def norm_cdf(z: float) -> float:
    """Standard normal CDF, via erfc so the lower tail keeps its relative precision."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """Standard normal quantile (0 < p < 1), from statistics.NormalDist (Wichura's AS241)."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"norm_ppf needs 0 < p < 1, got {p}")
    return statistics.NormalDist().inv_cdf(p)


def _kolmogorov_sf(lam: float) -> float:
    """P(K > lam) for the Kolmogorov distribution, the limit law of sqrt(n) * D."""
    if lam <= 0.0:
        return 1.0
    if lam < 1.18:  # the theta-function form converges fast here
        y = math.exp(-math.pi ** 2 / (8.0 * lam * lam))
        return 1.0 - math.sqrt(2.0 * math.pi) / lam * math.fsum(y ** ((2 * k - 1) ** 2) for k in range(1, 8))
    x = math.exp(-2.0 * lam * lam)
    return 2.0 * math.fsum((-1) ** (k - 1) * x ** (k * k) for k in range(1, 8))


# ---------- description and one-sample intervals ----------
def _sorted_quantile(xs: list[float], q: float) -> float:
    h = (len(xs) - 1) * q
    lo = min(math.floor(h), len(xs) - 1)
    return xs[lo] + (h - lo) * (xs[min(lo + 1, len(xs) - 1)] - xs[lo])


def quantile(x: Floats, q: float) -> float:
    """Type-7 sample quantile (R's default, numpy's "linear"): linear interpolation between the order
    statistics at position (n - 1) * q. Needs n >= 1 and 0 <= q <= 1."""
    xs, q = sorted(_values(x)), _number(q, "q")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    return _sorted_quantile(xs, q)


def describe(x: Floats) -> dict:
    """n, mean, sd (n - 1 denominator), se = sd / sqrt(n), median, type-7 q25 and q75, iqr, min and max.
    For n == 1, sd and se are NaN (the only NaN this module returns)."""
    xs = sorted(_values(x))
    sd = math.sqrt(_var(xs)) if len(xs) > 1 else math.nan
    q25, q75 = _sorted_quantile(xs, 0.25), _sorted_quantile(xs, 0.75)
    return {"n": len(xs), "mean": _mean(xs), "sd": sd, "se": sd / math.sqrt(len(xs)), "median": statistics.median(xs),
            "q25": q25, "q75": q75, "iqr": q75 - q25, "min": xs[0], "max": xs[-1]}


def mean_ci_t(x: Floats, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided (1 - alpha) Student-t CI for the mean: mean +- t(1 - alpha/2, n - 1) * sd / sqrt(n).
    Assumes independent values from a roughly normal population (or a large n). n >= 2."""
    xs, alpha = _values(x, min_n=2), _alpha(alpha)
    m, se = _mean(xs), math.sqrt(_var(xs) / len(xs))
    half = t_ppf(1.0 - alpha / 2.0, len(xs) - 1) * se
    return m - half, m + half


# ---------- bootstrap ----------
def _percentile_interval(boots: list[float], alpha: float) -> tuple[float, float]:
    ordered = sorted(boots)
    return _sorted_quantile(ordered, alpha / 2.0), _sorted_quantile(ordered, 1.0 - alpha / 2.0)


def _sample_acceleration(samples: list[list[float]], stat: Callable[..., float]) -> float:
    """BCa acceleration for stat(*samples) over independent samples (Efron and Tibshirani 1993, 15.4; as
    scipy.stats.bootstrap): each sample is jackknifed in turn, the others held fixed, giving leave-one-out stats j
    with mean m and U = (n - 1)(m - j); a = sum_samples(sum U^3 / n^3) / (6 sum_samples(sum U^2 / n^2)^1.5).
    A sample whose leave-one-out stats are constant after snapping contributes nothing; a = 0 if all do. For one
    sample this is sum((m - j)^3) / (6 sum((m - j)^2)^1.5)."""
    nums, dens = [], []
    for k, xs in enumerate(samples):
        jack = [_apply(stat, *samples[:k], xs[:i] + xs[i + 1:], *samples[k + 1:]) for i in range(len(xs))]
        if _is_constant(jack):
            continue
        n, m = len(jack), _mean(jack)
        u = [(n - 1) * (m - j) for j in jack]
        nums.append(math.fsum(v ** 3 for v in u) / n ** 3)
        dens.append(math.fsum(v ** 2 for v in u) / n ** 2)
    return math.fsum(nums) / (6.0 * math.fsum(dens) ** 1.5) if dens else 0.0


def _jackknife_acceleration(xs: list[float], stat: Stat) -> float:
    """BCa acceleration for one sample: sum((m - j)^3) / (6 sum((m - j)^2)^1.5) over the leave-one-out stats j."""
    return _sample_acceleration([xs], stat)


def _bca_level(z0: float, accel: float, q: float) -> float:
    num = z0 + norm_ppf(q)
    if 1.0 - accel * num <= 0.0:
        raise ValueError("BCa is undefined for this sample (1 - a(z0 + z) <= 0); use method='percentile'")
    return norm_cdf(z0 + num / (1.0 - accel * num))


def _bca_bounds(theta: float, accel: float, boots: list[float], alpha: float) -> tuple[float, float]:
    """BCa interval from bootstrap replicates of a statistic whose observed value is theta, given its acceleration
    (Efron and Tibshirani 1993, 14.3; as scipy.stats.bootstrap). z0 = Phi^-1(share of replicates below theta,
    ties counting half, compared after snapping)."""
    ordered = sorted(boots)
    keys, theta = snapped(ordered), round(theta, TIE_DECIMALS)
    below, above = bisect_left(keys, theta), len(keys) - bisect_right(keys, theta)
    share = (below + 0.5 * (len(keys) - below - above)) / len(keys)
    if not 0.0 < share < 1.0:
        raise ValueError("BCa is undefined: the statistic lies outside every bootstrap replicate; "
                         "use method='percentile'")
    z0 = norm_ppf(share)
    return (_sorted_quantile(ordered, _bca_level(z0, accel, alpha / 2.0)),
            _sorted_quantile(ordered, _bca_level(z0, accel, 1.0 - alpha / 2.0)))


def _bca_interval(xs: list[float], stat: Stat, boots: list[float], alpha: float) -> tuple[float, float]:
    """One-sample BCa interval for stat(xs) from its bootstrap replicates."""
    return _bca_bounds(_apply(stat, list(xs)), _jackknife_acceleration(xs, stat), boots, alpha)


def bootstrap_ci(x: Floats, stat: Stat = statistics.fmean, n_boot: int = 20_000, alpha: float = 0.05,
                 seed: int = 0, method: str = "bca") -> tuple[float, float]:
    """Two-sided (1 - alpha) bootstrap CI for stat(x) from n_boot resamples with replacement; assumes independent
    units (one value per seed), n >= 2. "percentile": type-7 alpha/2 and 1 - alpha/2 quantiles of the replicates.
    "bca": bias-corrected and accelerated (Efron 1987), jackknife acceleration; ValueError where undefined."""
    xs = _values(x, min_n=2)
    n_boot, alpha, rng = _count(n_boot, "n_boot", minimum=1), _alpha(alpha), _rng(seed)
    if method not in ("bca", "percentile"):
        raise ValueError(f"method must be 'bca' or 'percentile', got {method!r}")
    boots = [_apply(stat, rng.choices(xs, k=len(xs))) for _ in range(n_boot)]
    return _percentile_interval(boots, alpha) if method == "percentile" else _bca_interval(xs, stat, boots, alpha)


def _two_sample_boots(xs: list[float], ys: list[float], stat: Stat, n_boot: int,
                      rng: random.Random) -> list[tuple[float, float]]:
    """(stat(x*), stat(y*)) per replicate; x and y are resampled independently, x first."""
    return [(_apply(stat, rng.choices(xs, k=len(xs))), _apply(stat, rng.choices(ys, k=len(ys))))
            for _ in range(n_boot)]


def bootstrap_diff_ci(x: Floats, y: Floats, stat: Stat = statistics.fmean, n_boot: int = 20_000,
                      alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Two-sided (1 - alpha) percentile bootstrap CI for stat(y) - stat(x), resampling x and y
    independently (unpaired; for paired data use bootstrap_ci on the differences). Each n >= 2."""
    xs, ys = _values(x, "x", 2), _values(y, "y", 2)
    n_boot, alpha, rng = _count(n_boot, "n_boot", minimum=1), _alpha(alpha), _rng(seed)
    return _percentile_interval([sy - sx for sx, sy in _two_sample_boots(xs, ys, stat, n_boot, rng)], alpha)


def _ratio_of(stat: Stat) -> Callable[[list[float], list[float]], float]:
    """The two-sample statistic stat(y) / stat(x)."""
    return lambda xs, ys: _apply(stat, ys) / _apply(stat, xs)


def bootstrap_ratio_ci(x: Floats, y: Floats, stat: Stat = statistics.fmean, n_boot: int = 20_000,
                       alpha: float = 0.05, seed: int = 0, method: str = "percentile") -> tuple[float, float]:
    """Two-sided (1 - alpha) bootstrap CI for stat(y) / stat(x), resampling x and y independently (each n >= 2).
    "percentile": type-7 quantiles of the replicates. "bca": bias-corrected and accelerated, each sample jackknifed
    in turn for the acceleration; ValueError where undefined. Raises ValueError if stat(x), any resampled stat(x)
    or any leave-one-out stat(x) is zero after snapping."""
    xs, ys = _values(x, "x", 2), _values(y, "y", 2)
    n_boot, alpha, rng = _count(n_boot, "n_boot", minimum=1), _alpha(alpha), _rng(seed)
    if method not in ("bca", "percentile"):
        raise ValueError(f"method must be 'bca' or 'percentile', got {method!r}")
    if _is_zero(_apply(stat, list(xs))):
        raise ValueError("stat(x) is zero, so the ratio stat(y) / stat(x) is undefined")
    pairs = _two_sample_boots(xs, ys, stat, n_boot, rng)
    if any(_is_zero(sx) for sx, _ in pairs):
        raise ValueError("a resampled stat(x) is zero, so the bootstrap ratio is undefined")
    boots = [sy / sx for sx, sy in pairs]
    if method == "percentile":
        return _percentile_interval(boots, alpha)
    if any(_is_zero(_apply(stat, xs[:i] + xs[i + 1:])) for i in range(len(xs))):
        raise ValueError("a leave-one-out stat(x) is zero, so the BCa acceleration is undefined")
    ratio = _ratio_of(stat)
    return _bca_bounds(ratio(xs, ys), _sample_acceleration([xs, ys], ratio), boots, alpha)


# ---------- proportions ----------
def _binomial_args(k: object, n: object, alpha: object) -> tuple[int, int, float]:
    n_int, k_int = _count(n, "n", minimum=1), _count(k, "k")
    if k_int > n_int:
        raise ValueError(f"k must be <= n, got k={k_int}, n={n_int}")
    return k_int, n_int, _alpha(alpha)


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score CI for the binomial proportion k / n, two-sided (1 - alpha), without continuity
    correction. Assumes n independent trials with one success probability."""
    k, n, alpha = _binomial_args(k, n, alpha)
    z = norm_ppf(1.0 - alpha / 2.0)
    p, denom = k / n, 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (0.0 if k == 0 else max(0.0, centre - half)), (1.0 if k == n else min(1.0, centre + half))


def _cp_lower(k: int, n: int, tail: float) -> float:
    """The p solving P(X >= k | n, p) = I_p(k, n - k + 1) = tail (0 when k = 0)."""
    return 0.0 if k == 0 else _bisect(lambda p: betainc(k, n - k + 1, p) < tail, 0.0, 1.0)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided CI for k / n: the bounds solve P(X >= k) = alpha/2 and
    P(X <= k) = alpha/2, by bisection on betainc. Conservative: coverage >= 1 - alpha."""
    k, n, alpha = _binomial_args(k, n, alpha)
    return _cp_lower(k, n, alpha / 2.0), 1.0 - _cp_lower(n - k, n, alpha / 2.0)


# ---------- two independent samples ----------
def _welch_parts_of(mx: float, vx: float, nx: int, my: float, vy: float, ny: int) -> tuple[float, float, float]:
    """(my - mx, its standard error, Welch-Satterthwaite df) from each sample's mean, variance (n - 1) and size."""
    sx, sy = vx / nx, vy / ny
    df = (sx + sy) ** 2 / (sx * sx / (nx - 1) + sy * sy / (ny - 1))
    return my - mx, math.sqrt(sx + sy), df


def _welch_parts(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    """(mean(y) - mean(x), its standard error, Welch-Satterthwaite df)."""
    return _welch_parts_of(_mean(xs), _var(xs), len(xs), _mean(ys), _var(ys), len(ys))


def welch_t(x: Floats, y: Floats) -> dict:
    """Welch's unequal-variance t test, two-sided, Welch-Satterthwaite df; t = (mean(y) - mean(x)) / se (scipy's
    ttest_ind(x, y) reports x minus y). Assumes independent, roughly normal samples, each n >= 2. If both are
    constant after snapping: ValueError, unless the means are equal (t = 0, p = 1, df = nx + ny - 2)."""
    xs, ys = _values(x, "x", 2), _values(y, "y", 2)
    if _is_constant(xs) and _is_constant(ys):
        if not _is_zero(_mean(ys) - _mean(xs)):
            raise ValueError("both samples are constant with different means: t is undefined")
        return {"t": 0.0, "df": float(len(xs) + len(ys) - 2), "p": 1.0}
    diff, se, df = _welch_parts(xs, ys)
    return {"t": diff / se, "df": df, "p": _t_two_sided_p(diff / se, df)}


def _midranks(values: list[float]) -> tuple[list[float], list[int]]:
    """1-based average ranks of the snapped values, and the size of every tie group."""
    keys = snapped(values)
    groups = [(value, sum(1 for _ in group)) for value, group in groupby(sorted(keys))]
    ends = accumulate(size for _, size in groups)
    rank_of = {value: end - (size - 1) / 2.0 for (value, size), end in zip(groups, ends, strict=True)}
    return [rank_of[k] for k in keys], [size for _, size in groups]


def _mwu_counts(n1: int, n2: int) -> list[int]:
    """counts[u] = orderings with U = u: the Gaussian binomial coefficient [n1 + n2, n1]_q, built as the
    product over k = 1..n1 of (1 - q^(n2 + k)) / (1 - q^k), truncated at degree n1 * n2."""
    counts = [1] + [0] * (n1 * n2)
    for k in range(1, n1 + 1):
        times = [v - (counts[u - n2 - k] if u >= n2 + k else 0) for u, v in enumerate(counts)]
        counts = [0] * len(times)
        for r in range(k):  # dividing by (1 - q^k) is a cumulative sum with stride k
            counts[r::k] = accumulate(times[r::k])
    return counts


def _exact_two_sided_p(counts: list[int], observed: int) -> float:
    """2 * min(P(S <= observed), P(S >= observed)), capped at 1, for a null distribution given by counts."""
    return min(1.0, 2 * min(sum(counts[:observed + 1]), sum(counts[observed:])) / sum(counts))


def mann_whitney(x: Floats, y: Floats) -> dict:
    """Mann-Whitney U (Wilcoxon rank-sum) test, two-sided; assumes independent samples. u is U for x: its rank
    sum minus nx(nx + 1)/2 (midranks; ties decided after snapping), i.e. pairs with x > y plus half the ties.
    "exact" (no ties, nx and ny <= 30): exact null. "normal": tie- and continuity-corrected approximation."""
    xs, ys = _values(x, "x"), _values(y, "y")
    n1, n2 = len(xs), len(ys)
    ranks, ties = _midranks(xs + ys)
    u = math.fsum(ranks[:n1]) - n1 * (n1 + 1) / 2.0
    if max(ties) == 1 and max(n1, n2) <= MWU_EXACT_MAX_N:
        return {"u": u, "p": _exact_two_sided_p(_mwu_counts(n1, n2), round(u)), "method": "exact"}
    n = n1 + n2
    var = n1 * n2 / 12.0 * ((n + 1) - sum(t ** 3 - t for t in ties) / (n * (n - 1)))
    if var <= 0.0:  # every value tied, so u == n1 * n2 / 2
        return {"u": u, "p": 1.0, "method": "normal"}
    z = (abs(u - n1 * n2 / 2.0) - 0.5) / math.sqrt(var)
    return {"u": u, "p": min(1.0, math.erfc(z / math.sqrt(2.0))), "method": "normal"}


def _ks_exact_p(n1: int, n2: int, h: int) -> float:
    """P(D >= h / lcm(n1, n2)) for continuous data: the share of the C(n1 + n2, n1) orderings whose
    lattice path leaves the band |i * n2/g - j * n1/g| < h, in exact integers (Hodges 1958)."""
    if h == 0:
        return 1.0
    a, b = n2 // math.gcd(n1, n2), n1 // math.gcd(n1, n2)
    row = [1 if j * b < h else 0 for j in range(n2 + 1)]  # paths to (i, j) that stayed inside the band
    for i in range(1, n1 + 1):
        above, row = row, []
        for j, up in enumerate(above):
            row.append(up + (row[j - 1] if j else 0) if abs(i * a - j * b) < h else 0)
    total = math.comb(n1 + n2, n1)
    return (total - row[-1]) / total


def ks_2samp(x: Floats, y: Floats) -> dict:
    """Two-sample Kolmogorov-Smirnov test, two-sided; d = max |F_x - F_y| over the snapped values. "exact" if
    nx * ny <= 10000: path counting (Hodges 1958). Else "asymptotic": the Kolmogorov distribution at (sqrt(m)
    + 0.12 + 0.11 / sqrt(m)) * d, m = nx ny / (nx + ny) (Stephens 1970). Assumes continuous data; ties: conservative."""
    xs, ys = sorted(snapped(_values(x, "x"))), sorted(snapped(_values(y, "y")))
    n1, n2 = len(xs), len(ys)
    a, b = n2 // math.gcd(n1, n2), n1 // math.gcd(n1, n2)
    h = max(abs(bisect_right(xs, v) * a - bisect_right(ys, v) * b) for v in set(xs + ys))
    d = h / (n1 * a)
    if n1 * n2 <= KS_EXACT_MAX_CELLS:
        return {"d": d, "p": _ks_exact_p(n1, n2, h), "method": "exact"}
    m = n1 * n2 / (n1 + n2)
    lam = (math.sqrt(m) + 0.12 + 0.11 / math.sqrt(m)) * d
    return {"d": d, "p": min(1.0, max(0.0, _kolmogorov_sf(lam))), "method": "asymptotic"}


def _mean_diff(a: list[float], b: list[float]) -> float:
    return statistics.fmean(b) - statistics.fmean(a)


def permutation_test(x: Floats, y: Floats, stat: Callable[[list[float], list[float]], float] = _mean_diff,
                     n_perm: int = 20_000, seed: int = 0) -> dict:
    """Two-sample Monte Carlo permutation test, two-sided; assumes the groups are exchangeable under H0.
    observed = stat(x, y), by default mean(y) - mean(x). Each of n_perm permutations shuffles the pooled
    values into groups of the original sizes; p = (1 + #{|perm| >= |observed| - 1e-12}) / (1 + n_perm)."""
    xs, ys = _values(x, "x"), _values(y, "y")
    n_perm, rng = _count(n_perm, "n_perm", minimum=1), _rng(seed)
    observed = _apply(stat, list(xs), list(ys))
    pooled, nx, threshold = xs + ys, len(xs), abs(observed) - PERMUTATION_TOLERANCE
    perms = (rng.sample(pooled, len(pooled)) for _ in range(n_perm))
    hits = sum(1 for perm in perms if abs(_apply(stat, perm[:nx], perm[nx:])) >= threshold)
    return {"observed": observed, "p": (1 + hits) / (1 + n_perm)}


def tost_welch(x: Floats, y: Floats, low: float, high: float, alpha: float = 0.05) -> dict:
    """Equivalence test (TOST): two one-sided Welch t tests on diff = mean(y) - mean(x), H0: diff <= low or
    diff >= high. p_lower is the one-sided p for diff > low, p_upper for diff < high; p = their max and
    equivalent = p < alpha, exactly when ci, the (1 - 2 alpha) Welch CI for diff, lies inside (low, high).
    Requires low < 0 < high, 0 < alpha < 0.5 and n >= 2 each; ValueError if both samples are constant."""
    xs, ys = _values(x, "x", 2), _values(y, "y", 2)
    low, high = _margins(low, high)
    alpha = _alpha(alpha, upper=0.5)
    if _is_constant(xs) and _is_constant(ys):
        raise ValueError("both samples are constant: the Welch standard error is 0")
    return _tost(*_welch_parts(xs, ys), low, high, alpha)


def tost_welch_summary(mean_x: float, sd_x: float, n_x: int, mean_y: float, sd_y: float, n_y: int, low: float,
                       high: float, alpha: float = 0.05) -> dict:
    """tost_welch from each sample's mean, sample standard deviation (n - 1 divisor) and size, for when only those
    are known. Same result and validation; n >= 2 and sd >= 0 each; ValueError if both standard deviations are 0."""
    mx, vx, nx = _summary(mean_x, sd_x, n_x, "x")
    my, vy, ny = _summary(mean_y, sd_y, n_y, "y")
    low, high = _margins(low, high)
    alpha = _alpha(alpha, upper=0.5)
    if vx == 0.0 and vy == 0.0:
        raise ValueError("both standard deviations are 0: the Welch standard error is 0")
    return _tost(*_welch_parts_of(mx, vx, nx, my, vy, ny), low, high, alpha)


def _margins(low: object, high: object) -> tuple[float, float]:
    lo, hi = _number(low, "low"), _number(high, "high")
    if not lo < 0.0 < hi:
        raise ValueError(f"margins must satisfy low < 0 < high, got low={lo}, high={hi}")
    return lo, hi


def _summary(mean: object, sd: object, n: object, name: str) -> tuple[float, float, int]:
    """(mean, variance, n) from a sample's mean, sample standard deviation and size, validated."""
    m, s = _number(mean, f"{name} mean"), _number(sd, f"{name} sd")
    if s < 0.0:
        raise ValueError(f"{name} sd must be >= 0, got {sd!r}")
    return m, s * s, _count(n, f"{name} n", 2)


def _tost(diff: float, se: float, df: float, low: float, high: float, alpha: float) -> dict:
    p_lower, p_upper = _t_sf((diff - low) / se, df), t_cdf((diff - high) / se, df)
    half, p = t_ppf(1.0 - alpha, df) * se, max(p_lower, p_upper)
    return {"diff": diff, "ci": (diff - half, diff + half), "p_lower": p_lower, "p_upper": p_upper, "p": p,
            "equivalent": p < alpha}


# ---------- effect sizes (y minus x) ----------
def cohens_d(x: Floats, y: Floats) -> float:
    """Cohen's d for y minus x: (mean(y) - mean(x)) / sqrt(((nx - 1) sx^2 + (ny - 1) sy^2) / (nx + ny - 2)).
    Assumes similar variances. Needs nx + ny >= 3 and samples that are not both constant."""
    xs, ys = _values(x, "x"), _values(y, "y")
    if len(xs) + len(ys) < 3:
        raise ValueError("cohens_d needs at least 3 values in total")
    if _is_constant(xs) and _is_constant(ys):
        raise ValueError("both samples are constant: the pooled SD is 0")
    return (_mean(ys) - _mean(xs)) / math.sqrt((_ss(xs) + _ss(ys)) / (len(xs) + len(ys) - 2))


def hedges_g(x: Floats, y: Floats) -> float:
    """Hedges' g for y minus x: cohens_d times the exact small-sample correction J(m) = Gamma(m/2) /
    (sqrt(m/2) Gamma((m - 1)/2)), m = nx + ny - 2 (about 1 - 3/(4m - 1)). Needs nx + ny >= 4."""
    xs, ys = _values(x, "x"), _values(y, "y")
    m = len(xs) + len(ys) - 2
    if m < 2:
        raise ValueError("hedges_g needs at least 4 values in total")
    return cohens_d(xs, ys) * math.exp(math.lgamma(m / 2.0) - math.lgamma((m - 1) / 2.0)) / math.sqrt(m / 2.0)


def cliffs_delta(x: Floats, y: Floats) -> float:
    """Cliff's delta for y vs x: P(Y > X) - P(Y < X) over all nx * ny pairs, in [-1, 1].
    Pairs are compared after snapping, so float noise counts as a tie."""
    xs, ys = sorted(snapped(_values(x, "x"))), snapped(_values(y, "y"))
    more = sum(bisect_left(xs, v) for v in ys)
    less = sum(len(xs) - bisect_right(xs, v) for v in ys)
    return (more - less) / (len(xs) * len(ys))


def hodges_lehmann(x: Floats, y: Floats) -> float:
    """Hodges-Lehmann shift estimate for y minus x: the median of all nx * ny differences y_j - x_i
    (uses O(nx * ny) memory)."""
    xs, ys = _values(x, "x"), _values(y, "y")
    return statistics.median([b - a for a in xs for b in ys])


# ---------- paired differences (H0: centred at 0) ----------
def paired_t(d: Floats, alpha: float = 0.05) -> dict:
    """One-sample t test of mean(d) = 0 on paired differences, two-sided, with the (1 - alpha) t CI for
    the mean difference. Assumes independent pairs with roughly normal differences; n >= 2. If every
    difference is equal after snapping: t = 0 and p = 1 when they are zero, else ValueError (t = inf)."""
    ds, alpha = _values(d, "d", 2), _alpha(alpha)
    n, m = len(ds), _mean(ds)
    if _is_constant(ds):
        if not _is_zero(m):
            raise ValueError("every difference is the same nonzero value: t is infinite")
        return {"t": 0.0, "df": float(n - 1), "p": 1.0, "ci": (m, m)}
    se = math.sqrt(_var(ds) / n)
    half = t_ppf(1.0 - alpha / 2.0, n - 1) * se
    return {"t": m / se, "df": float(n - 1), "p": _t_two_sided_p(m / se, n - 1), "ci": (m - half, m + half)}


def _subset_sum_counts(weights: list[int]) -> list[int]:
    """counts[s] = number of subsets of weights that sum to s."""
    counts = [1]
    for w in weights:
        padded = counts + [0] * w
        counts = [v + (padded[s - w] if s >= w else 0) for s, v in enumerate(padded)]
    return counts


def _wilcoxon_normal_p(w_plus: float, n_used: int, offset: int, ties: list[int]) -> float:
    """Normal approximation with tie correction and no continuity correction (scipy's default). Under
    Pratt, `offset` zeros hold ranks 1..offset, which leave the mean and variance (Cureton 1967)."""
    total = offset + n_used
    mean = (total * (total + 1) - offset * (offset + 1)) / 4.0
    var = ((total * (total + 1) * (2 * total + 1) - offset * (offset + 1) * (2 * offset + 1)) / 24.0
           - sum(t ** 3 - t for t in ties) / 48.0)
    return min(1.0, math.erfc(abs(w_plus - mean) / math.sqrt(2.0 * var)))


def wilcoxon_signed_rank(d: Floats, zero_method: str = "wilcox") -> dict:
    """Wilcoxon signed-rank test that paired differences are symmetric about 0, two-sided. w_plus: rank sum of
    |d| over positive d (midranks); zeros and ties are decided after snapping. zero_method "wilcox" drops zeros
    before ranking; "pratt" ranks then drops them, so nonzero ranks start at n_zero + 1. "exact" (n_used <= 25,
    no ties among nonzero |d|): exact null given those ranks. "normal": tie-corrected approximation (Cureton's
    for Pratt), no continuity correction. All-zero d gives p = 1.0 with n_used = 0."""
    if zero_method not in ("wilcox", "pratt"):
        raise ValueError(f"zero_method must be 'wilcox' or 'pratt', got {zero_method!r}")
    ds = snapped(_values(d, "d"))
    nonzero = [v for v in ds if v != 0.0]
    n_zero = len(ds) - len(nonzero)
    if not nonzero:
        return {"w_plus": 0.0, "n_used": 0, "n_zero": n_zero, "p": 1.0, "method": "exact"}
    offset = n_zero if zero_method == "pratt" else 0
    ranks, ties = _midranks([abs(v) for v in nonzero])
    ranks = [r + offset for r in ranks]
    w_plus = math.fsum(r for r, v in zip(ranks, nonzero, strict=True) if v > 0)
    exact = max(ties) == 1 and len(nonzero) <= WILCOXON_EXACT_MAX_N
    p = (_exact_two_sided_p(_subset_sum_counts([round(r) for r in ranks]), round(w_plus)) if exact
         else _wilcoxon_normal_p(w_plus, len(nonzero), offset, ties))
    return {"w_plus": w_plus, "n_used": len(nonzero), "n_zero": n_zero, "p": p,
            "method": "exact" if exact else "normal"}


def sign_test(d: Floats) -> dict:
    """Exact binomial sign test that positive and negative differences are equally likely, two-sided: p = min(1,
    2 P(Bin(n, 1/2) <= min(n_pos, n_neg))). Zeros (snapped) are dropped into n_zero; all-zero d gives p = 1.0."""
    ds = snapped(_values(d, "d"))
    n_pos, n_neg = sum(1 for v in ds if v > 0), sum(1 for v in ds if v < 0)
    n = n_pos + n_neg
    tail = sum(math.comb(n, i) for i in range(min(n_pos, n_neg) + 1))
    return {"n_pos": n_pos, "n_neg": n_neg, "n_zero": len(ds) - n, "p": min(1.0, 2 * tail / 2 ** n)}


def _subset_sums(values: list[int]) -> list[int]:
    """All 2^k subset sums, indexed by bit mask (bit i set means values[i] is included)."""
    sums = [0]
    for v in values:
        sums = sums + [s + v for s in sums]
    return sums


def _signflip_exact(values: list[int]) -> float:
    """Share of the 2^n sign vectors with |sum(s * v)| >= |sum(v)|, meeting in the middle: with P the
    sum of the values kept positive, sum(s * v) = 2P - total, extreme when P >= hi or P <= lo."""
    total = sum(values)
    if total == 0:
        return 1.0
    hi, lo = -(-(total + abs(total)) // 2), (total - abs(total)) // 2
    left, right = _subset_sums(values[:len(values) // 2]), sorted(_subset_sums(values[len(values) // 2:]))
    hits = sum(len(right) - bisect_left(right, hi - a) + bisect_right(right, lo - a) for a in left)
    return hits / 2 ** len(values)


def _signflip_mc(values: list[int], n_mc: int, rng: random.Random) -> float:
    total = sum(values)
    chunks = [values[i:i + _SIGNFLIP_CHUNK] for i in range(0, len(values), _SIGNFLIP_CHUNK)]
    tables = [(len(chunk), _subset_sums(chunk)) for chunk in chunks]
    draws = (sum(table[rng.getrandbits(k)] for k, table in tables) for _ in range(n_mc))
    return (1 + sum(1 for part in draws if abs(2 * part - total) >= abs(total))) / (1 + n_mc)


def signflip_test(d: Floats, n_mc: int = 200_000, seed: int = 0) -> float:
    """Sign-flip permutation test of mean(d) = 0 on paired differences, two-sided; assumes d symmetric about 0
    under H0. Values are snapped and scaled to exact integers, so sums tie exactly. n <= 30: all 2^n sign vectors
    (meet in the middle; n_mc, seed unused), p = #{|S| >= |S_obs|} / 2^n. Else p = (1 + hits) / (1 + n_mc)."""
    ds = _values(d, "d")
    n_mc, rng = _count(n_mc, "n_mc", minimum=1), _rng(seed)
    scaled = [round(v * 10 ** TIE_DECIMALS) for v in ds]
    return _signflip_exact(scaled) if len(scaled) <= SIGNFLIP_EXACT_MAX_N else _signflip_mc(scaled, n_mc, rng)


# ---------- multiple comparisons ----------
def _stepwise(pvals: Floats, step_up: bool) -> list[float]:
    """Holm (step-down: running max of (m - r) p over ascending p) or Benjamini-Hochberg (step-up: running
    min of m p / (m - r) over descending p), each capped at 1, returned in the original order."""
    ps = _values(pvals, "pvals")
    if any(not 0.0 <= p <= 1.0 for p in ps):
        raise ValueError(f"p-values must be in [0, 1], got {[p for p in ps if not 0.0 <= p <= 1.0][0]}")
    m = len(ps)
    order = sorted(range(m), key=ps.__getitem__, reverse=step_up)
    scaled = (min(1.0, (m / (m - r) if step_up else m - r) * ps[i]) for r, i in enumerate(order))
    adjusted = dict(zip(order, accumulate(scaled, min if step_up else max), strict=True))
    return [adjusted[i] for i in range(m)]


def holm(pvals: Floats) -> list[float]:
    """Holm step-down adjusted p-values (familywise error control under any dependence), in the original
    order; monotone in the raw p-values and capped at 1."""
    return _stepwise(pvals, step_up=False)


def benjamini_hochberg(pvals: Floats) -> list[float]:
    """Benjamini-Hochberg step-up adjusted p-values (false discovery rate control for independent or
    positively dependent tests), in the original order; monotone and capped at 1."""
    return _stepwise(pvals, step_up=True)


# ---------- censored time to event ----------
def _survival_data(times: Floats, events: Sequence[int], suffix: str = "") -> list[tuple[float, int]]:
    """Validated (snapped time, event) pairs: finite times >= 0 and events that are 0 or 1."""
    ts, es = _values(times, "times" + suffix), _items(events, "events" + suffix)
    if min(ts) < 0.0:
        raise ValueError(f"times{suffix} must be >= 0, got {min(ts)}")
    if len(es) != len(ts):
        raise ValueError(f"events{suffix} has {len(es)} values but times{suffix} has {len(ts)}")
    for i, e in enumerate(es):
        if e is None or isinstance(e, (str, bytes)) or e not in (0, 1):
            raise ValueError(f"events{suffix}[{i}] = {e!r}; events must be 1 (reached) or 0 (censored)")
    return list(zip(snapped(ts), [int(e) for e in es], strict=True))


def _km_rows(data: list[tuple[float, int]]) -> list[tuple[float, float, int, int, float]]:
    """(t, S(t), at_risk, n_events, Greenwood sum of d / (n (n - d))) at each distinct event time."""
    rows, at_risk, surv, greenwood = [], len(data), 1.0, 0.0
    for t, group in groupby(sorted(data), key=lambda r: r[0]):
        events = [e for _, e in group]
        died = sum(events)
        if died:
            surv *= 1.0 - died / at_risk
            greenwood += died / (at_risk * (at_risk - died)) if at_risk > died else math.inf
            rows.append((t, surv, at_risk, died, greenwood))
        at_risk -= len(events)
    return rows


def kaplan_meier(times: Floats, events: Sequence[int]) -> list[tuple[float, float, int, int]]:
    """Kaplan-Meier estimate as (t, S(t), at_risk, n_events) at each distinct event time, ascending ([] if every
    run is censored). events[i] = 1: reached at times[i]; 0: censored there. Times are grouped after snapping;
    runs censored at an event time are at risk then. Assumes censoring independent of the outcome."""
    return [row[:4] for row in _km_rows(_survival_data(times, events))]


def _loglog_band(surv: float, greenwood: float, z: float) -> tuple[float, float] | None:
    """Pointwise log(-log) CI (lower, upper) for S(t) with Greenwood's variance; None where S is 0."""
    if not 0.0 < surv < 1.0:
        return None
    spread = math.exp(z * math.sqrt(greenwood) / -math.log(surv))
    return surv ** spread, surv ** (1.0 / spread)


def kaplan_meier_band(times: Floats, events: Sequence[int], alpha: float = 0.05
                      ) -> list[tuple[float, float, float | None, float | None]]:
    """Kaplan-Meier estimate with its pointwise (1 - alpha) log(-log) Greenwood band, as (t, S(t), lower, upper) at
    each distinct event time. lower and upper are None where S(t) is 0 or 1, where the band is undefined."""
    z = norm_ppf(1.0 - _alpha(alpha) / 2.0)
    out: list[tuple[float, float, float | None, float | None]] = []
    for t, surv, _, _, greenwood in _km_rows(_survival_data(times, events)):
        lower, upper = _loglog_band(surv, greenwood, z) or (None, None)
        out.append((t, surv, lower, upper))
    return out


def _first_at_or_below_half(curve: list[tuple[float, float]]) -> float | None:
    """The first t whose value is <= 0.5 (compared after snapping), or None."""
    return next((t for t, v in curve if round(v - 0.5, TIE_DECIMALS) <= 0.0), None)


def km_median(times: Floats, events: Sequence[int], alpha: float = 0.05) -> dict:
    """Kaplan-Meier median with its Brookmeyer-Crowley (1 - alpha) CI, log(-log) transform. median: first event
    time with S(t) <= 0.5 (snapped), else None. lo / hi: first event time at which the lower / upper pointwise
    log(-log) Greenwood band for S(t) is <= 0.5, so [lo, hi) holds the times whose band contains 0.5; None if
    the band never gets there. The band is undefined, and skipped, where S(t) = 0."""
    rows = _km_rows(_survival_data(times, events))
    z = norm_ppf(1.0 - _alpha(alpha) / 2.0)
    bands = [(r[0], band) for r in rows if (band := _loglog_band(r[1], r[4], z)) is not None]
    return {"median": _first_at_or_below_half([(r[0], r[1]) for r in rows]),
            "lo": _first_at_or_below_half([(t, band[0]) for t, band in bands]),
            "hi": _first_at_or_below_half([(t, band[1]) for t, band in bands])}


def rmst(times: Floats, events: Sequence[int], tau: float) -> dict:
    """Restricted mean survival time, the area under the Kaplan-Meier curve on [0, tau] (for time-to-threshold
    data, the mean time to reach the threshold with runs capped at tau), and its Greenwood-based variance
    sum_k A_k^2 d_k / (n_k (n_k - d_k)), A_k = area from event time t_k to tau. Needs 0 < tau <= max(times)."""
    data, tau = _survival_data(times, events), _number(tau, "tau")
    if not (tau > 0.0 and round(tau - max(t for t, _ in data), TIE_DECIMALS) <= 0.0):
        raise ValueError(f"tau must satisfy 0 < tau <= max(times), got {tau}")
    rows = [r for r in _km_rows(data) if r[0] <= tau]
    knots = [0.0] + [r[0] for r in rows] + [tau]
    areas = [s * (b - a) for s, a, b in zip([1.0] + [r[1] for r in rows], knots[:-1], knots[1:], strict=True)]
    after = list(accumulate(reversed(areas)))[::-1]  # after[k] = sum(areas[k:])
    var = math.fsum(after[k + 1] ** 2 * d / (n * (n - d)) for k, (_, _, n, d, _) in enumerate(rows) if n > d)
    return {"rmst": math.fsum(areas), "se": math.sqrt(var)}


def _risk_table(g1: list[tuple[float, int]], g2: list[tuple[float, int]]) -> list[tuple[int, int, int, int]]:
    """(at risk 1, at risk 2, events 1, events 2) at each distinct event time of the pooled data."""
    pooled = sorted([(t, e, 0) for t, e in g1] + [(t, e, 1) for t, e in g2])
    rows, at_risk = [], (len(g1), len(g2))
    for _, group in groupby(pooled, key=lambda r: r[0]):
        members = list(group)
        died = tuple(sum(e for _, e, g in members if g == k) for k in (0, 1))
        if sum(died):
            rows.append((*at_risk, *died))
        at_risk = tuple(at_risk[k] - sum(1 for *_, g in members if g == k) for k in (0, 1))
    return rows


def logrank(times1: Floats, events1: Sequence[int], times2: Floats, events2: Sequence[int]) -> dict:
    """Log-rank (Mantel-Cox) test that two groups share one time-to-event distribution, two-sided: chi2 =
    (O1 - E1)^2 / V over the distinct (snapped) event times with hypergeometric V, p from chi-square with 1 df.
    Assumes independent censoring. Raises ValueError when there is no information (no events)."""
    rows = _risk_table(_survival_data(times1, events1, "1"), _survival_data(times2, events2, "2"))
    var = math.fsum((d1 + d2) * n1 * n2 * (n1 + n2 - d1 - d2) / ((n1 + n2) ** 2 * (n1 + n2 - 1))
                    for n1, n2, d1, d2 in rows if n1 + n2 > 1)
    if var <= 0.0:
        raise ValueError("the log-rank test is undefined: there are no informative events")
    diff = math.fsum(d1 - (d1 + d2) * n1 / (n1 + n2) for n1, n2, d1, d2 in rows)
    return {"chi2": diff * diff / var, "p": math.erfc(math.sqrt(diff * diff / var / 2.0))}


# ---------- 2x2 tables ----------
def _table_weight(row1: int, col1: int, n: int, k: int) -> int:
    """Hypergeometric weight of the table with k in the top-left cell and the given margins."""
    return math.comb(row1, k) * math.comb(n - row1, col1 - k)


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Fisher's exact test for the 2x2 table [[a, b], [c, d]] (success rates: a, b = successes, failures of group
    1; c, d = group 2), two-sided: the total probability of the tables with these margins that are at most
    (1 + 1e-7) times as probable as the observed one (R's rule), summed in exact integers."""
    a, b, c, d = (_count(v, name) for v, name in zip((a, b, c, d), "abcd", strict=True))
    row1, col1, n = a + b, a + c, a + b + c + d
    weights = [_table_weight(row1, col1, n, k) for k in range(max(0, col1 - (n - row1)), min(row1, col1) + 1)]
    scale, observed = round(1.0 / FISHER_RELATIVE_TOLERANCE), _table_weight(row1, col1, n, a)
    return min(1.0, sum(w for w in weights if w * scale <= observed * (scale + 1)) / sum(weights))

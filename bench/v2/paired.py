"""Two rows trained at the same seeds, compared seed by seed (bench/v2/PLAN.md, Global Constraints).

Seeds are the units. The primary test is a sign-flip permutation on the per-seed differences, rounded to 9 decimals
so that float noise is not a difference; the t interval and a bootstrap interval are reported beside it.
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cross-platform"))

from analysis import stats  # noqa: E402

LEARNING_P = 0.1        # the brief: "p > 0.1 two-sided check against Phase 1 returns across 12 seeds"
LEARNING_MIN_PAIRS = 12
N_BOOT = 20_000


def _by_seed(data: dict, metric: str) -> dict[int, float | None]:
    return {run["seed"]: run.get(metric) for run in data["runs"]}


def _bootstrap(diffs: list[float]) -> tuple[float, float]:
    if len(set(diffs)) <= 1:  # every resample has the same mean
        return diffs[0], diffs[0]
    return stats.bootstrap_ci(diffs, n_boot=N_BOOT)


def paired_comparison(base: dict, option: dict, metric: str) -> dict:
    """Per-seed differences (option - base) in `metric` on the seeds both rows hold, and the paired tests on them.

    A shared seed without the metric is an error: dropping the pair would hide a failed or unscored run."""
    a, b = _by_seed(base, metric), _by_seed(option, metric)
    seeds = sorted(set(a) & set(b))
    if len(seeds) < 2:
        raise ValueError(f"{base['row']} and {option['row']} share {len(seeds)} seed{'s' if len(seeds) != 1 else ''}: "
                         "a paired comparison needs at least 2")
    for data, values in ((base, a), (option, b)):
        missing = [seed for seed in seeds if values[seed] is None]
        if missing:
            raise ValueError(f"{data['row']}: no {metric} at seeds {missing}")
    diffs = stats.snapped([b[seed] - a[seed] for seed in seeds])
    t = stats.paired_t(diffs)
    return {"base": base["row"], "option": option["row"], "metric": metric, "seeds": seeds, "n": len(seeds),
            "base_mean": statistics.fmean(a[seed] for seed in seeds),
            "option_mean": statistics.fmean(b[seed] for seed in seeds),
            "diffs": diffs, "mean_diff": statistics.fmean(diffs),
            "signflip_p": stats.signflip_test(diffs), "t": t, "bootstrap_ci": _bootstrap(diffs)}


def learning_kept(result: dict) -> tuple[bool, str]:
    """Phase 2's learning check on a paired comparison: no difference detected at p > 0.1, or a higher score."""
    if result["n"] < LEARNING_MIN_PAIRS:
        return False, f"{result['n']} paired seeds: the check needs {LEARNING_MIN_PAIRS}"
    p, diff = result["signflip_p"], result["mean_diff"]
    if p > LEARNING_P:
        return True, f"no difference detected (p = {p:.3g}, needs > {LEARNING_P})"
    if diff > 0:
        return True, f"the option scores higher (mean difference {diff:+.1f}, p = {p:.3g})"
    return False, f"the option scores lower (mean difference {diff:+.1f}, p = {p:.3g}, needs > {LEARNING_P})"


def report(result: dict) -> str:
    t, (lo, hi) = result["t"], result["bootstrap_ci"]
    return "\n".join([
        f"{result['option']} minus {result['base']}, {result['metric']}, {result['n']} seeds paired "
        f"({result['seeds'][0]}-{result['seeds'][-1]})",
        f"  means: {result['base_mean']:.1f} -> {result['option_mean']:.1f}; mean difference "
        f"{result['mean_diff']:+.1f}",
        f"  sign-flip permutation (primary): p = {result['signflip_p']:.4g}",
        f"  paired t: t = {t['t']:.2f}, df = {t['df']:.0f}, p = {t['p']:.4g}, 95% interval "
        f"{t['ci'][0]:+.1f} to {t['ci'][1]:+.1f}",
        f"  bootstrap 95% interval of the mean difference: {lo:+.1f} to {hi:+.1f}",
    ])

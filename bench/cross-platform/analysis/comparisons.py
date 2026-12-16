"""The comparisons of BENCHMARK_PLAN.md section 9 (with amendments 1, 3 and 5), on runs loaded by analysis/runs.py.

The unit is the run: one value per run, and runs are independent. Nothing is paired across engines, because a seed
does not pair two engines (their random streams differ), so every comparison is unpaired. In every two-group function
here, differences, ratios and effect sizes are of a relative to b: mean(a) - mean(b), mean(a) / mean(b), and so on.
cross_engine passes MetalPuffer as a and PufferLib as b, so a ratio above 1 means MetalPuffer is faster.

A statistic that is undefined for the data (both samples constant, no events, ...) is reported as {"error": ...} in
place of its result. Nothing is dropped silently: every function reports how many runs lacked the value it needs.
"""

from __future__ import annotations

import random
import statistics
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import stats  # noqa: E402
from analysis.runs import Run  # noqa: E402

N_BOOT = 20_000
ALPHA = 0.05
TOST_MARGIN_SHARE = 0.05  # +-5% of the PufferLib defaults arm's mean final score
PRIMARY_THRESHOLDS = (20.0, 50.0, 100.0)
SECONDARY_THRESHOLDS = (200.0, 432.0, 864.0)  # described only, never tested
ARMS = ("defaults", "tuned")
THROUGHPUT_METRICS = ("steady_sps", "end_to_end_sps")
NATIVE_LABEL = ("sensitivity analysis (amendment 5): final checkpoints played in each engine's own env; unadjusted p "
                "values, outside the Holm families")


def _tried(fn: Callable[..., object], *args: object, **kwargs: object) -> object:
    """fn's result, or {"error": message} when the statistic is undefined for these data."""
    try:
        return fn(*args, **kwargs)
    except ValueError as err:
        return {"error": str(err)}


def _p(result: object) -> float | None:
    return result.get("p") if isinstance(result, dict) else None


def _two_samples(a: list[float], b: list[float], n_boot: int, seed: int) -> dict:
    """The descriptive statistics and tests every two-group comparison of values reports (section 9)."""
    return {"a": stats.describe(a), "b": stats.describe(b),
            "a_mean_ci95": _tried(stats.mean_ci_t, a), "b_mean_ci95": _tried(stats.mean_ci_t, b),
            "a_median_ci95": _tried(stats.bootstrap_ci, a, statistics.median, n_boot=n_boot, seed=seed),
            "b_median_ci95": _tried(stats.bootstrap_ci, b, statistics.median, n_boot=n_boot, seed=seed),
            "welch": _tried(stats.welch_t, b, a), "mann_whitney": _tried(stats.mann_whitney, b, a),
            "hedges_g": _tried(stats.hedges_g, b, a), "cliffs_delta": _tried(stats.cliffs_delta, b, a)}


def compare_rates(a: Sequence[Run], b: Sequence[Run], metric: str, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Throughput: a run-level rate (a Run attribute) of a against b. A run without the rate (a killed run has no
    end-to-end rate, a run without a log no steady rate) is counted in "missing" and left out."""
    av, a_missing = stats.drop_missing([getattr(r, metric) for r in a])
    bv, b_missing = stats.drop_missing([getattr(r, metric) for r in b])
    out = {"metric": metric, "n": [len(av), len(bv)], "missing": [a_missing, b_missing]}
    if min(len(av), len(bv)) < 2:
        return {**out, "error": "an arm has fewer than 2 runs with this rate"}
    return {**out, **_two_samples(av, bv, n_boot, seed), "ratio_of_means": statistics.fmean(av) / statistics.fmean(bv),
            "ratio_ci95": _tried(stats.bootstrap_ratio_ci, bv, av, n_boot=n_boot, seed=seed, method="bca")}


def _survival(runs: Sequence[Run], threshold: float, secondary: bool = False) -> list[tuple[float, int]]:
    return [r.time_to(threshold, secondary) for r in runs]


def summarize_threshold(runs: Sequence[Run], threshold: float, secondary: bool = False) -> dict:
    """One arm at one threshold: success rate with its Wilson interval, the Kaplan-Meier curve and its median with
    the log-log interval, and the steps at which the runs that reached it got there. Every run counts: one that
    never reached the threshold, crashed or was killed is censored at its exit."""
    data = _survival(runs, threshold, secondary)
    times, events = [t for t, _ in data], [e for _, e in data]
    reached = sum(events)
    steps = [s for r in runs if (s := r.steps_to(threshold)) is not None]
    return {"threshold": threshold, "time": "secondary" if secondary else "primary", "n": len(runs),
            "reached": reached, "success_rate": reached / len(runs), "success_ci95": stats.wilson_ci(reached, len(runs)),
            "km": stats.kaplan_meier(times, events), "km_median": stats.km_median(times, events),
            "steps_to_threshold": stats.describe(steps) if steps else None}


def _area(data: Sequence[tuple[float, int]], tau: float) -> float:
    """The area under the Kaplan-Meier curve on [0, tau]. Past the last observation the curve keeps its last value:
    0 when the curve reached 0, which the horizon rule guarantees for the point estimate; the bootstrap needs the
    convention for resamples that happen to end earlier (amendment 3)."""
    times, events = [t for t, _ in data], [e for _, e in data]
    last_time = max(times)
    if tau <= last_time:
        return stats.rmst(times, events, tau)["rmst"]
    curve = stats.kaplan_meier(times, events)
    last_value = curve[-1][1] if curve else 1.0
    return stats.rmst(times, events, last_time)["rmst"] + last_value * (tau - last_time)


def _ends_above_zero(data: Sequence[tuple[float, int]]) -> bool:
    curve = stats.kaplan_meier([t for t, _ in data], [e for _, e in data])
    return not curve or round(curve[-1][1], stats.TIE_DECIMALS) > 0.0


def rmst_horizon(a: Sequence[Run], b: Sequence[Run], a_data: Sequence[tuple[float, int]],
                 b_data: Sequence[tuple[float, int]]) -> dict:
    """tau: the shorter of the two arms' longest run times (section 9), except that a Kaplan-Meier curve still
    above 0 at its last observation is unknown past it, so tau stops there (amendment 3)."""
    tau_plan = min(max(r.exit_wall - r.launch_wall for r in a), max(r.exit_wall - r.launch_wall for r in b))
    limits = {name: max(t for t, _ in data) for name, data in (("a", a_data), ("b", b_data))
              if _ends_above_zero(data) and max(t for t, _ in data) < tau_plan}
    return {"tau_plan": tau_plan, "tau": min([tau_plan, *limits.values()]), "tau_limited_by": sorted(limits)}


def _rmst_diff_ci(a_data: list[tuple[float, int]], b_data: list[tuple[float, int]], tau: float, n_boot: int,
                  seed: int) -> tuple[float, float]:
    """Percentile bootstrap interval for RMST(a) - RMST(b), resampling runs within each arm."""
    rng = random.Random(seed)
    diffs = [_area(rng.choices(a_data, k=len(a_data)), tau) - _area(rng.choices(b_data, k=len(b_data)), tau)
             for _ in range(n_boot)]
    return stats.quantile(diffs, ALPHA / 2.0), stats.quantile(diffs, 1.0 - ALPHA / 2.0)


def compare_threshold(a: Sequence[Run], b: Sequence[Run], threshold: float, n_boot: int = N_BOOT,
                      seed: int = 0) -> dict:
    """Time to threshold (primary definition), a against b: each arm summarized, the log-rank test, Fisher's exact
    test on the success rates, and the RMST of each arm up to tau with a bootstrap interval for the difference."""
    a_data, b_data = _survival(a, threshold), _survival(b, threshold)
    horizon = rmst_horizon(a, b, a_data, b_data)
    tau = horizon["tau"]
    rmst_a, rmst_b = _area(a_data, tau), _area(b_data, tau)
    reached_a, reached_b = sum(e for _, e in a_data), sum(e for _, e in b_data)
    return {"threshold": threshold, "a": summarize_threshold(a, threshold), "b": summarize_threshold(b, threshold),
            "logrank": _tried(stats.logrank, [t for t, _ in a_data], [e for _, e in a_data],
                              [t for t, _ in b_data], [e for _, e in b_data]),
            "fisher_p": stats.fisher_exact(reached_a, len(a) - reached_a, reached_b, len(b) - reached_b),
            "rmst": {**horizon, "a": rmst_a, "b": rmst_b, "diff": rmst_a - rmst_b,
                     "diff_ci95": _rmst_diff_ci(a_data, b_data, tau, n_boot, seed)}}


def final_score(r: Run) -> float | None:
    """The evaluator's final score: the primary measure."""
    return r.final_score


def native_score(r: Run) -> float | None:
    """The final checkpoint's score in its own engine's env (amendment 5)."""
    return r.native.score if r.native is not None else None


def compare_final(a: Sequence[Run], b: Sequence[Run], margin: float, n_boot: int = N_BOOT, seed: int = 0,
                  value: Callable[[Run], float | None] = final_score) -> dict:
    """Final score, a against b: the tests use the runs that have a score; the runs that have none (amendment 1)
    are counted, and a sensitivity analysis repeats the tests with them scored 0. TOST tests equivalence within
    +-margin. `value` picks the score: the evaluator's by default, or native_score."""
    def tests(av: list[float], bv: list[float]) -> dict:
        return {"n": [len(av), len(bv)], **_two_samples(av, bv, n_boot, seed),
                "tost": _tried(stats.tost_welch, bv, av, -margin, margin), "ks": _tried(stats.ks_2samp, bv, av)}

    a_values, b_values = [value(r) for r in a], [value(r) for r in b]
    av, a_missing = stats.drop_missing(a_values)
    bv, b_missing = stats.drop_missing(b_values)
    zeros = ([0.0 if v is None else v for v in a_values], [0.0 if v is None else v for v in b_values])
    return {**tests(av, bv), "missing": [a_missing, b_missing], "margin": margin,
            "sensitivity_zero": tests(*zeros)}


def with_holm(tests: Sequence[dict]) -> list[dict]:
    """Copies of the tests with p_holm, Holm's adjustment within each family; None where p is None."""
    adjusted: dict[int, float] = {}
    for family in {t["family"] for t in tests}:
        members = [i for i, t in enumerate(tests) if t["family"] == family and t["p"] is not None]
        if members:  # a family that is wholly pending has nothing to adjust
            adjusted.update(zip(members, stats.holm([tests[i]["p"] for i in members]), strict=True))
    return [{**t, "p_holm": adjusted.get(i)} for i, t in enumerate(tests)]


def _by_kind(runs: Sequence[Run]) -> dict[str, list[Run]]:
    kinds: dict[str, list[Run]] = {}
    for r in runs:
        kinds.setdefault(r.kind, []).append(r)
    return kinds


def _one_sample(values: Sequence[float | None], n_boot: int, seed: int) -> dict:
    """Section 9's description of one arm's values: n, mean, median, SD, IQR, the t interval for the mean and the
    BCa interval for the median. "missing" counts runs without a value."""
    present, missing = stats.drop_missing(values)
    out: dict = {"missing": missing, "describe": stats.describe(present) if present else None}
    if len(present) > 1:
        out["mean_ci95"] = _tried(stats.mean_ci_t, present)
        out["median_ci95"] = _tried(stats.bootstrap_ci, present, statistics.median, n_boot=n_boot, seed=seed)
    return out


def _describe_native(group: Sequence[Run], n_boot: int, seed: int) -> dict | None:
    """Amendment 5, for one arm: native scores, their difference from the evaluator's final scores, the share of
    envs whose two copies never parted, and the step at which the others did (each run's median). None when no run
    of the arm was played natively."""
    played = [r for r in group if r.native is not None]
    if not played:
        return None

    def minus_evaluator(r: Run) -> float | None:
        native = native_score(r)
        return native - r.final_score if native is not None and r.final_score is not None else None

    def never_diverged(r: Run) -> float | None:
        n = r.native
        return (n.envs - n.diverged) / n.envs if n is not None and n.envs and n.diverged is not None else None

    return {"n": len(played), "score": _one_sample([native_score(r) for r in played], n_boot, seed),
            "minus_evaluator": _one_sample([minus_evaluator(r) for r in played], n_boot, seed),
            "never_diverged_share": _one_sample([never_diverged(r) for r in played], n_boot, seed),
            "median_divergence_step": _one_sample([r.native.median_step for r in played if r.native], n_boot,
                                                  seed)}


def _secondary_time(group: Sequence[Run]) -> dict | None:
    """Section 5's secondary time to each primary threshold: the primary time less the run's startup, so from the zero
    of the engine's clock. Described only, never tested. A run without a startup time (no checkpoint or engine log
    point to anchor it on) is counted as missing; None for an arm without checkpoints."""
    if not any(r.checkpoints for r in group):
        return None
    timed = [r for r in group if r.startup_s is not None]
    return {"missing": len(group) - len(timed),
            "thresholds": [summarize_threshold(timed, t, secondary=True) for t in PRIMARY_THRESHOLDS] if timed else []}


def describe_engine(runs: Sequence[Run], n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """One engine on its own: rates and final scores per arm, every threshold of both ladders, and the secondary
    time to each primary threshold."""
    out = {}
    for kind, group in sorted(_by_kind(runs).items()):
        out[kind] = {"n": len(group), "completed": sum(r.completed for r in group),
                     "rates": {m: _one_sample([getattr(r, m) for r in group], n_boot, seed)
                               for m in THROUGHPUT_METRICS},
                     "final_score": _one_sample([r.final_score for r in group], n_boot, seed),
                     "train_return_end": _one_sample([r.train_return_end for r in group], n_boot, seed),
                     "native": _describe_native(group, n_boot, seed),
                     "thresholds": [summarize_threshold(group, t) for t in PRIMARY_THRESHOLDS + SECONDARY_THRESHOLDS]
                     if any(r.checkpoints for r in group) else [],
                     "secondary_time": _secondary_time(group)}
    return out


def _pending(metal: dict[str, list[Run]], cuda: dict[str, list[Run]], kind: str) -> dict | None:
    """{"status": "pending", ...} when either engine has no runs of this kind yet, else None."""
    missing = [name for name, groups in (("MetalPuffer", metal), ("PufferLib", cuda)) if not groups.get(kind)]
    return {"status": "pending", "reason": f"no {kind} runs yet from {' or '.join(missing)}"} if missing else None


def _native_pending(metal: dict[str, list[Run]], cuda: dict[str, list[Run]], kind: str) -> dict | None:
    """Like _pending, and also pending while either engine's runs of this kind have no native evaluation."""
    pending = _pending(metal, cuda, kind)
    if pending is not None:
        return pending
    missing = [name for name, groups in (("MetalPuffer", metal), ("PufferLib", cuda))
               if not any(r.native is not None for r in groups[kind])]
    return {"status": "pending", "reason": f"no native evaluations yet from {' or '.join(missing)}"} if missing else None


def native_final(metal: dict[str, list[Run]], cuda: dict[str, list[Run]], n_boot: int = N_BOOT,
                 seed: int = 0) -> dict:
    """Amendment 5: section 9's final-score comparison repeated on native scores, its TOST margin 5% of the
    PufferLib defaults arm's mean native score. A sensitivity analysis: no Holm family."""
    defaults, _ = stats.drop_missing([native_score(r) for r in cuda.get("defaults", [])])
    margin = TOST_MARGIN_SHARE * statistics.fmean(defaults) if defaults else None
    arms = {arm: _native_pending(metal, cuda, arm)
            or (compare_final(metal[arm], cuda[arm], margin, n_boot, seed, value=native_score) if margin
                else {"error": "the PufferLib defaults arm has no native score, so the TOST margin is undefined"})
            for arm in ARMS}
    return {"label": NATIVE_LABEL, "arms": arms}


def cross_engine(metal_runs: Sequence[Run], cuda_runs: Sequence[Run], n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Every planned comparison of MetalPuffer (a) against PufferLib (b), with Holm's correction in each family.
    Pending until both platforms have runs; a kind of run one side lacks is pending, and its tests carry no p."""
    if not cuda_runs or not metal_runs:
        side = "PufferLib on the RTX 5090" if not cuda_runs else "MetalPuffer on the M4"
        return {"status": "pending", "reason": f"{side} has not run, so there is nothing to compare yet"}
    metal, cuda = _by_kind(metal_runs), _by_kind(cuda_runs)
    tests: list[dict] = []
    track_a = _pending(metal, cuda, "track_a")
    throughput = {m: track_a or compare_rates(metal["track_a"], cuda["track_a"], m, n_boot, seed)
                  for m in THROUGHPUT_METRICS}
    tests += [{"family": "throughput", "name": f"track_a {m} (Welch)", "p": _p(c.get("welch"))}
              for m, c in throughput.items()]
    timing = {arm: _pending(metal, cuda, arm) or {t: compare_threshold(metal[arm], cuda[arm], t, n_boot, seed)
                                                  for t in PRIMARY_THRESHOLDS}
              for arm in ARMS}
    tests += [{"family": "time_to_threshold", "name": f"{arm} T={t:g} (log-rank)",
               "p": None if "status" in timing[arm] else _p(timing[arm][t]["logrank"])}
              for arm in ARMS for t in PRIMARY_THRESHOLDS]
    pufferlib_defaults, _ = stats.drop_missing([r.final_score for r in cuda.get("defaults", [])])
    margin = TOST_MARGIN_SHARE * statistics.fmean(pufferlib_defaults) if pufferlib_defaults else None
    finals = {arm: _pending(metal, cuda, arm) or (compare_final(metal[arm], cuda[arm], margin, n_boot, seed) if margin
                                                  else {"error": "the PufferLib defaults arm has no final score, "
                                                                 "so the TOST margin is undefined"})
              for arm in ARMS}
    tests += [{"family": "final_score", "name": f"{arm} (Welch)", "p": _p(c.get("welch"))} for arm, c in finals.items()]
    ladder = {engine: {arm: [summarize_threshold(groups[arm], t) for t in SECONDARY_THRESHOLDS] if groups.get(arm)
                       else {"status": "pending", "reason": f"no {arm} runs yet"} for arm in ARMS}
              for engine, groups in (("metalpuffer", metal), ("pufferlib", cuda))}
    return {"status": "calculated", "a": "metalpuffer", "b": "pufferlib", "throughput": throughput,
            "time_to_threshold": timing, "final_score": finals, "tests": with_holm(tests), "secondary_ladder": ladder,
            "native_final_score": native_final(metal, cuda, n_boot, seed)}

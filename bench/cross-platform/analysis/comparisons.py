"""The comparisons of BENCHMARK_PLAN.md section 9 (with amendments 1, 3, 5 and 11), on runs loaded by
analysis/runs.py.

The unit is the run: one value per run, and runs are independent. Nothing is paired across engines, because a seed
does not pair two engines (their random streams differ), so every comparison is unpaired. In every two-group function
here, differences, ratios and effect sizes are of a relative to b: mean(a) - mean(b), mean(a) / mean(b), and so on.
cross_engine passes MetalPuffer as a and PufferLib as b, so a ratio above 1 means MetalPuffer is faster.

A statistic that is undefined for the data (both samples constant, no events, ...) is reported as {"error": ...} in
place of its result. Nothing is dropped silently: every function reports how many runs lacked the value it needs.

Time to a threshold has four bases. PRIMARY is section 5's: launch to the checkpoint's file time. SECONDARY subtracts
the run's cold start. ENGINE is the engine clock at the checkpoint (amendment 11). When a run's file times were lost,
PRIMARY is the lower bound of its reconstructed time and UPPER the upper bound; for measured times UPPER is PRIMARY.
"""

from __future__ import annotations

import random
import statistics
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import runs as run_records, stats  # noqa: E402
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
PRIMARY, SECONDARY, ENGINE, UPPER = "primary", "secondary", "engine", "upper"
TIMERS: dict[str, Callable[[Run, float], tuple[float, int]]] = {
    PRIMARY: lambda r, threshold: r.time_to(threshold),
    SECONDARY: lambda r, threshold: r.time_to(threshold, secondary=True),
    ENGINE: lambda r, threshold: r.engine_time_to(threshold),
    UPPER: lambda r, threshold: r.time_to(threshold, bound=run_records.UPPER)}
BOUNDS = {"lower": PRIMARY, "upper": UPPER}  # amendment 11: the basis that times each bound
LAUNCH_LABEL = ("sensitivity analysis (amendment 11): launch to threshold, with PufferLib's reconstructed times at "
                "their lower and at their upper bound; outside section 9's Holm families, and adjusted only within "
                "each bound's six tests, for the amendment's decision rule")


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


def _basis(secondary: bool, basis: str | None) -> str:
    return basis or (SECONDARY if secondary else PRIMARY)


def _survival(runs: Sequence[Run], threshold: float, basis: str = PRIMARY) -> list[tuple[float, int]]:
    return [TIMERS[basis](r, threshold) for r in runs]


def summarize_threshold(runs: Sequence[Run], threshold: float, secondary: bool = False,
                        basis: str | None = None) -> dict:
    """One arm at one threshold: success rate with its Wilson interval, the Kaplan-Meier curve and its median with
    the log-log interval, and the steps at which the runs that reached it got there. Every run counts: one that
    never reached the threshold, crashed or was killed is censored at its exit (on the engine clock, at its clock's
    last point). `basis` names the time; without it, section 5's primary or secondary."""
    basis = _basis(secondary, basis)
    data = _survival(runs, threshold, basis)
    times, events = [t for t, _ in data], [e for _, e in data]
    reached = sum(events)
    steps = [s for r in runs if (s := r.steps_to(threshold)) is not None]
    return {"threshold": threshold, "time": basis, "n": len(runs),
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


def _run_time(r: Run, basis: str) -> float:
    """A run's run time: launch to exit, or on the engine clock its last log point (amendment 11)."""
    return (r.training_s or 0.0) if basis == ENGINE else r.exit_wall - r.launch_wall


def rmst_horizon(a: Sequence[Run], b: Sequence[Run], a_data: Sequence[tuple[float, int]],
                 b_data: Sequence[tuple[float, int]], basis: str = PRIMARY) -> dict:
    """tau: the shorter of the two arms' longest run times (section 9), except that a Kaplan-Meier curve still
    above 0 at its last observation is unknown past it, so tau stops there (amendment 3)."""
    tau_plan = min(max(_run_time(r, basis) for r in a), max(_run_time(r, basis) for r in b))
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
                      seed: int = 0, basis: str = PRIMARY) -> dict:
    """Time to threshold (the primary definition unless `basis` names another), a against b: each arm summarized,
    the log-rank test, Fisher's exact test on the success rates, and the RMST of each arm up to tau with a bootstrap
    interval for the difference."""
    a_data, b_data = _survival(a, threshold, basis), _survival(b, threshold, basis)
    horizon = rmst_horizon(a, b, a_data, b_data, basis)
    tau = horizon["tau"]
    rmst_a, rmst_b = _area(a_data, tau), _area(b_data, tau)
    reached_a, reached_b = sum(e for _, e in a_data), sum(e for _, e in b_data)
    return {"threshold": threshold, "a": summarize_threshold(a, threshold, basis=basis),
            "b": summarize_threshold(b, threshold, basis=basis),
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


def _engine_time(group: Sequence[Run]) -> dict | None:
    """Amendment 11's time to every threshold of both ladders: the engine clock at the first checkpoint that reached
    it. A run with a checkpoint its log cannot time (no log, or a log that ends before it) is counted as missing;
    None for an arm without checkpoints."""
    if not any(r.checkpoints for r in group):
        return None
    timed = [r for r in group if r.has_engine_times]
    return {"missing": len(group) - len(timed),
            "thresholds": [summarize_threshold(timed, t, basis=ENGINE) for t in PRIMARY_THRESHOLDS + SECONDARY_THRESHOLDS]
            if timed else []}


def _by_second_change(lost: Sequence[Run]) -> list[dict]:
    """The middle of each run's offset window, by the third of the budget in which its file times first change
    second. Under a steady rate the window does not depend on where that is."""
    thirds: list[list[float]] = [[], [], []]
    for r in lost:
        window = r.offset_window
        if r.second_changes and window is not None:
            thirds[min(3 * r.second_changes[0] // r.budget_steps, 2)].append((window[0] + window[1]) / 2.0)
    return [{"third_of_budget": i + 1, "n": len(mids), "window_mid_s": stats.describe(mids) if mids else None}
            for i, mids in enumerate(thirds)]


def _reconstructed(group: Sequence[Run]) -> dict | None:
    """Amendment 11, for an arm whose checkpoint file times were lost: every threshold again at the upper bound
    (the arm's "thresholds" are at the lower), how far apart the bounds are, and the check against the whole
    seconds that survived. None for an arm whose times were measured."""
    lost = [r for r in group if r.times_lost and r.checkpoints]
    if not lost:
        return None
    windows = [r.offset_window for r in lost]
    return {"runs": len(lost),
            "upper": [summarize_threshold(group, t, basis=UPPER) for t in PRIMARY_THRESHOLDS + SECONDARY_THRESHOLDS],
            "offset_upper_s": stats.describe([r.offset_upper_s for r in lost]),
            "inconsistent": [r.job_id for r in lost if not r.times_consistent],
            "window_width_s": stats.describe([hi - lo for lo, hi in windows]),
            "with_a_second_change": sum(bool(r.second_changes) for r in lost),
            "by_second_change": _by_second_change(lost),
            "per_run": [{"job_id": r.job_id, "window_s": list(w), "offset_upper_s": r.offset_upper_s,
                         "second_changes": list(r.second_changes)} for r, w in zip(lost, windows, strict=True)]}


def describe_engine(runs: Sequence[Run], n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """One engine on its own: rates and final scores per arm, every threshold of both ladders from launch and on
    the engine clock, the secondary time to each primary threshold, and amendment 11's account of lost times."""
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
                     "secondary_time": _secondary_time(group), "engine_time": _engine_time(group),
                     "reconstructed": _reconstructed(group)}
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


def _timing(metal: dict[str, list[Run]], cuda: dict[str, list[Run]], n_boot: int, seed: int, basis: str) -> dict:
    """Time to each primary threshold on one basis, MetalPuffer against PufferLib, for each arm."""
    return {arm: _pending(metal, cuda, arm) or {t: compare_threshold(metal[arm], cuda[arm], t, n_boot, seed, basis)
                                                for t in PRIMARY_THRESHOLDS}
            for arm in ARMS}


def _timing_tests(timing: dict, family: str) -> list[dict]:
    """The log-rank test of each arm and primary threshold, as members of one Holm family."""
    return [{"family": family, "name": f"{arm} T={t:g} (log-rank)",
             "p": None if "status" in timing[arm] else _p(timing[arm][t]["logrank"])}
            for arm in ARMS for t in PRIMARY_THRESHOLDS]


def _ladder(metal: dict[str, list[Run]], cuda: dict[str, list[Run]], basis: str) -> dict:
    """The secondary ladder, described for each engine and arm on one basis."""
    return {engine: {arm: [summarize_threshold(groups[arm], t, basis=basis) for t in SECONDARY_THRESHOLDS]
                     if groups.get(arm) else {"status": "pending", "reason": f"no {arm} runs yet"} for arm in ARMS}
            for engine, groups in (("metalpuffer", metal), ("pufferlib", cuda))}


def _ahead(a: float | None, b: float | None) -> str:
    """Which engine has the smaller value, a being MetalPuffer's: "neither" when neither has one."""
    if a is None or b is None:
        return "neither" if a is None and b is None else "pufferlib" if a is None else "metalpuffer"
    a, b = round(a, stats.TIE_DECIMALS), round(b, stats.TIE_DECIMALS)
    return "tie" if a == b else "metalpuffer" if a < b else "pufferlib"


def _conclusions(comparison: dict, p_holm: float | None) -> dict:
    """Amendment 11's four conclusions of one arm and primary threshold under one bound."""
    rmst = comparison["rmst"]
    lo, hi = rmst["diff_ci95"]
    return {"smaller_rmst": _ahead(rmst["a"], rmst["b"]), "rmst_interval_excludes_zero": lo > 0.0 or hi < 0.0,
            "logrank_significant": None if p_holm is None else p_holm < ALPHA,
            "smaller_km_median": _ahead(comparison["a"]["km_median"]["median"], comparison["b"]["km_median"]["median"])}


def _bound_conclusions(timing: dict, tests: Sequence[dict], ladder: dict) -> dict:
    """{(arm, threshold): its conclusions} under one bound: all four at each primary threshold, and the order of
    the Kaplan-Meier medians at each threshold of the secondary ladder. An arm one side lacks has none."""
    p_holm = {t["name"]: t["p_holm"] for t in tests}
    out: dict[tuple[str, float], dict] = {}
    for arm in ARMS:
        if "status" in timing[arm]:
            continue
        for t, comparison in timing[arm].items():
            out[(arm, t)] = _conclusions(comparison, p_holm[f"{arm} T={t:g} (log-rank)"])
        for a, b in zip(ladder["metalpuffer"][arm], ladder["pufferlib"][arm], strict=True):
            out[(arm, a["threshold"])] = {"smaller_km_median": _ahead(a["km_median"]["median"],
                                                                      b["km_median"]["median"])}
    return out


def bounds_check(lower: dict, upper: dict) -> dict:
    """Amendment 11's decision rule: every conclusion that differs between the two bounds, by arm and threshold."""
    changed = [{"arm": arm, "threshold": t, "conclusion": name, "lower": value, "upper": upper[(arm, t)][name]}
               for (arm, t), found in lower.items() for name, value in found.items()
               if upper[(arm, t)][name] != value]
    return {"status": "changed" if changed else "same", "changed": changed}


def launch_bounds(metal: dict[str, list[Run]], cuda: dict[str, list[Run]], n_boot: int = N_BOOT,
                  seed: int = 0) -> dict:
    """Amendment 11: launch to threshold compared once with each bound of the reconstructed times, and whether any
    conclusion differs between them. A sensitivity analysis: no test here enters section 9's families."""
    out: dict = {"label": LAUNCH_LABEL, "tests": {}, "secondary_ladder": {}}
    conclusions = {}
    for name, basis in BOUNDS.items():
        timing = _timing(metal, cuda, n_boot, seed, basis)
        tests = with_holm(_timing_tests(timing, f"launch_to_threshold ({name} bound)"))
        ladder = _ladder(metal, cuda, basis)
        out[name], out["tests"][name], out["secondary_ladder"][name] = timing, tests, ladder
        conclusions[name] = _bound_conclusions(timing, tests, ladder)
    out["conclusions"] = {name: [{"arm": arm, "threshold": t, **found} for (arm, t), found in by_key.items()]
                          for name, by_key in conclusions.items()}
    out["check"] = bounds_check(conclusions["lower"], conclusions["upper"])
    return out


def cross_engine(metal_runs: Sequence[Run], cuda_runs: Sequence[Run], n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Every planned comparison of MetalPuffer (a) against PufferLib (b), with Holm's correction in each family.
    Pending until both platforms have runs; a kind of run one side lacks is pending, and its tests carry no p.

    When either side's checkpoint file times were lost (amendment 11), time to threshold is on the engine clock, and
    launch to threshold is compared with each bound as a sensitivity analysis."""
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
    lost = any(r.times_lost for r in (*metal_runs, *cuda_runs))
    basis = ENGINE if lost else PRIMARY
    timing = _timing(metal, cuda, n_boot, seed, basis)
    tests += _timing_tests(timing, "time_to_threshold")
    pufferlib_defaults, _ = stats.drop_missing([r.final_score for r in cuda.get("defaults", [])])
    margin = TOST_MARGIN_SHARE * statistics.fmean(pufferlib_defaults) if pufferlib_defaults else None
    finals = {arm: _pending(metal, cuda, arm) or (compare_final(metal[arm], cuda[arm], margin, n_boot, seed) if margin
                                                  else {"error": "the PufferLib defaults arm has no final score, "
                                                                 "so the TOST margin is undefined"})
              for arm in ARMS}
    tests += [{"family": "final_score", "name": f"{arm} (Welch)", "p": _p(c.get("welch"))} for arm, c in finals.items()]
    out = {"status": "calculated", "a": "metalpuffer", "b": "pufferlib", "throughput": throughput,
           "time_basis": basis, "time_to_threshold": timing, "final_score": finals, "tests": with_holm(tests),
           "secondary_ladder": _ladder(metal, cuda, basis),
           "native_final_score": native_final(metal, cuda, n_boot, seed)}
    return {**out, "launch_to_threshold": launch_bounds(metal, cuda, n_boot, seed)} if lost else out
